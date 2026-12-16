"""Ray trainer for on-policy distillation.

This module owns the token teacher advantages of sampled and top-k OPD. It deliberately does not depend on critics or reward-model
roles.
"""

import torch
from codetiming import Timer

from verl.single_controller.ray import RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo.ray_trainer import RobotTrainerBase
from verl.trainer.roles import Role
from . import core_algos
from .contracts import (
    OPD_SECOND_RM_SCORES,
    OPD_SECOND_STUDENT_LOG_PROBS,
    OPD_SECOND_TEACHER_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_STD,
    OPD_STUDENT_SAMPLED_LOG_PROBS,
    OPD_TRANSITION_MEAN,
    OPD_TRANSITION_STD,
)


class OPDTrainer(RobotTrainerBase):
    """Shared on-policy distillation orchestration for OFT and Flow actions."""

    wandb_group = 'opd'

    @staticmethod
    def _student_score_inputs(student_out, mode, action_mode="oft"):
        """Keep the snapshot fields required by one OPD mode."""

        required = [OPD_STUDENT_SAMPLED_LOG_PROBS]
        if action_mode == 'flow':
            required += [OPD_TRANSITION_STD, OPD_TRANSITION_MEAN]
            required += [key for key in (OPD_SECOND_STUDENT_LOG_PROBS, OPD_SECOND_TRANSITION_STD,
                                         OPD_SECOND_TRANSITION_MEAN)
                         if key in student_out.batch.keys()]
        else:
            required += ['response_action_idx']
        if mode.endswith('_topk'):
            required += ['student_top_k_action_ids', 'student_top_k_log_probs']
        missing = [key for key in required if key not in student_out.batch.keys()]
        if missing:
            raise KeyError(f'OPD student scoring is missing: {missing}')
        return student_out.select(batch_keys=required)

    def init_workers(self):
        self.use_critic = False
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        actor_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        actor_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout],
            config=self.config.actor_rollout_ref,
            role='actor_rollout',
            opd_config=self.config.opd,
            teacher_config=self.config.teacher,
        )
        self.resource_pool_to_cls[actor_pool]['actor_rollout'] = actor_cls

        # Keep actor and teacher colocated even for val-only runs.  The Ray
        # wrapper requires the normal multi-role construction; dropping the
        # teacher role makes the generated WorkerDict inherit the actor worker
        # without forwarding its required constructor arguments.
        teacher_pool = self.resource_pool_manager.get_resource_pool(Role.Teacher)
        teacher_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.Teacher],
            config=self.config.teacher,
            opd_config=self.config.opd,
            policy_config=self.config.actor_rollout_ref,
        )
        self.resource_pool_to_cls[teacher_pool]['teacher'] = teacher_cls

        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            worker_group = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls
            )
            all_wg.update(worker_group.spawn(prefix_set=class_dict.keys()))
            self.wg_dicts.append(worker_group)

        self.teacher_wg = all_wg['teacher']
        self.teacher_wg.init_model()
        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

    def _prepare_training_batch(self, batch, metrics):
        top_k = int(self.config.opd.top_k)
        mode = core_algos.resolve_opd_mode(
            top_k, self.config.actor_rollout_ref.model.action_mode,
        )
        with Timer(name='reward', text="{name}: {seconds:.1f} seconds") as timer:
            # Sampled OPD reuses the rollout likelihoods, taken from the same policy at the
            # same temperature; only top-k candidates need a student pass.
            student_out = batch if top_k == 0 else self.actor_rollout_wg.compute_log_prob(batch)
            batch = batch.union(self._student_score_inputs(
                student_out, mode, self.config.actor_rollout_ref.model.action_mode,
            ))
            teacher_out = self.teacher_wg.compute_teacher_score(batch)
            batch = batch.union(teacher_out)
            if mode.endswith('_topk'):
                distillation_out = self.actor_rollout_wg.compute_distillation_reward(
                    batch
                )
                batch = batch.union(distillation_out)
        metrics['timing/reward_model'] = timer.last

        with Timer(name='adv', text="{name}: {seconds:.1f} seconds") as timer:
            reward_tensor_dict, reward_metrics = self.reward_fn(batch)
            batch.batch['token_level_scores'] = reward_tensor_dict['all']
            for key, value in reward_metrics.items():
                metrics['train_reward/' + key] = value
            for key, value in reward_tensor_dict.items():
                batch.batch[key] = value
            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']
            responses = batch.batch['responses']
            finish_step = torch.ceil(
                batch.batch['finish_step']
                / self.config.actor_rollout_ref.model.action_chunks_len
            ).long()
            steps = torch.arange(responses.size(1), device=responses.device)
            step_mask = steps.unsqueeze(0) < finish_step.unsqueeze(1)
            if OPD_SECOND_RM_SCORES in batch.batch.keys():
                # Both executed SDE steps take credit; reward_fn's metrics keep the first step.
                batch.batch['token_level_rewards'] = torch.cat(
                    [batch.batch['token_level_rewards'], batch.batch[OPD_SECOND_RM_SCORES]], dim=-1
                )
                second_metrics = core_algos.flow_teacher_gap_metrics(
                    batch.batch[OPD_SECOND_RM_SCORES],
                    batch.batch[OPD_SECOND_TRANSITION_MEAN],
                    batch.batch[OPD_SECOND_TEACHER_TRANSITION_MEAN],
                    batch.batch[OPD_SECOND_TRANSITION_STD],
                    batch.batch['flow_second_denoise_index'],
                    step_mask,
                    self.config.actor_rollout_ref.model.flow_num_steps,
                )
                for key, value in second_metrics.items():
                    metrics['train_reward/second_' + key] = value
            advantages, returns = core_algos.compute_direct_advantage(
                batch.batch['token_level_rewards'], step_mask
            )
            batch.batch['advantages'] = advantages
            batch.batch['returns'] = returns
            batch.meta_info['top_k'] = top_k
            batch.meta_info['temperature'] = (
                self.config.actor_rollout_ref.rollout.temperature
            )
        metrics['timing/adv'] = timer.last
        return batch
