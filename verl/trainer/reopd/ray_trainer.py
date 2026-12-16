"""LIBERO trainer folding standard OPD teacher credit into the environment PPO advantage.

The fusion is shared by the OFT and Flow action heads: both score [B, T, 56]
executed coordinates (OFT action bins, or the selected SDE transition for Flow).
"""

import json
import os

import torch
from codetiming import Timer
from omegaconf import open_dict

from verl.single_controller.ray import RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.opd import core_algos as opd_core_algos
from verl.trainer.opd.contracts import (
    OPD_SECOND_RM_SCORES,
    OPD_SECOND_TEACHER_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_MEAN,
    OPD_SECOND_TRANSITION_STD,
    OPD_STUDENT_SAMPLED_LOG_PROBS,
    OPD_TEACHER_SAMPLED_LOG_PROBS,
    OPD_TEACHER_TRANSITION_MEAN,
    OPD_TRANSITION_MEAN,
    OPD_TRANSITION_STD,
)
from verl.trainer.opd.ray_trainer import OPDTrainer
from verl.trainer.ppo.ray_trainer import RobotTrainerBase, compute_advantage
from verl.trainer.roles import Role
from . import core_algos


class ReOPDTrainer(RobotTrainerBase):
    """Action-only PPO/value on env advantages fused with executed-bin teacher credit."""

    wandb_group = 'reopd'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fusion_weights = core_algos.FusionWeightStrategy.from_config(
            self.config.reopd, self.config.trainer.total_epochs,
        )
        self._configure_warmup_horizon()
        self.reopd_step = 0
        self.action_mode = self.config.actor_rollout_ref.model.action_mode
        self.is_flow = self.action_mode == "flow"

    def _configure_warmup_horizon(self):
        """Base fresh-run warmup on fusion updates; preserve native resume schedules."""
        warmup_total_steps = self.fusion_weights.total_steps
        if self._resume_state is not None:
            saved_optim = self._resume_state['optimizer_config']
            # Older checkpoints based warmup on the full training horizon.
            warmup_total_steps = saved_optim.get('warmup_total_steps', saved_optim['total_training_steps'])
        with open_dict(self.config.actor_rollout_ref.actor.optim):
            self.config.actor_rollout_ref.actor.optim.warmup_total_steps = warmup_total_steps

    def _save_checkpoint_bundle(self, step):
        paths = super()._save_checkpoint_bundle(step)
        # Keep the JSON strategy available for inspection as well as trainer resume.
        with open(os.path.join(paths["actor"], "reopd_fusion_strategy_state.json"), "w", encoding="utf-8") as handle:
            json.dump(self.fusion_weights.state_dict(), handle, indent=2)
        return paths

    def _algorithm_checkpoint_state(self):
        return {'reopd_step': self.reopd_step, 'fusion_weights': self.fusion_weights.state_dict()}

    def _load_algorithm_checkpoint_state(self, state):
        self.reopd_step = state['reopd_step']
        self.fusion_weights = core_algos.FusionWeightStrategy(**state['fusion_weights'])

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
            role="actor_rollout",
            reopd_config=self.config.reopd,
            teacher_config=self.config.teacher,
        )
        self.resource_pool_to_cls[actor_pool]["actor_rollout"] = actor_cls

        teacher_pool = self.resource_pool_manager.get_resource_pool(Role.Teacher)
        teacher_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.Teacher],
            config=self.config.teacher,
            reopd_config=self.config.reopd,
            policy_config=self.config.actor_rollout_ref,
        )
        self.resource_pool_to_cls[teacher_pool]["teacher"] = teacher_cls

        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            worker_group = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls
            )
            all_wg.update(worker_group.spawn(prefix_set=class_dict.keys()))
            self.wg_dicts.append(worker_group)

        self.teacher_wg = all_wg["teacher"]
        self.teacher_wg.init_model()
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _decision_mask(self, batch):
        responses = batch.batch["responses"]
        chunk_length = int(self.config.actor_rollout_ref.model.action_chunks_len)
        finish_step = torch.ceil(batch.batch["finish_step"] / chunk_length).long()
        steps = torch.arange(responses.size(1), device=responses.device)
        return steps.unsqueeze(0) < finish_step.unsqueeze(1)

    @staticmethod
    def _value_diagnostics(batch, metrics, w_opd, valid_mask):
        """Log critic/values/* when the teacher returned V_T (reopd.teacher_value=True).

        Diagnostics only: V_T and V_S never change the fused advantage.
        """
        if w_opd <= 0.0 or "teacher_values" not in batch.batch.keys():
            return
        metrics.update(core_algos.value_diagnostics(
            batch.batch["teacher_values"].float(),
            batch.batch["old_values"][:, :valid_mask.size(1)].float(),
            batch.batch["returns"].float(),
            batch.batch["acc"].float(),
            valid_mask,
        ))

    def _fuse_advantages(self, batch, metrics, w_rl, w_opd, valid_mask):
        """Freeze env GAE plus executed-bin teacher credit for one fused PPO clip.

        The teacher credit is log q - log o of each executed bin. While w_opd > w_rl
        the env advantage is filtered by the teacher credit; after that the teacher
        credit is filtered by the env advantage (core_algos.build_fused_advantages).
        The teacher credit is first divided by its batch RMS over valid coordinates, the
        unit RMS of the whitened env advantage, so that w_rl and w_opd set the actual mix.
        """
        responses = batch.batch["responses"]
        teacher_gap = torch.zeros(
            responses.shape, dtype=torch.float32, device=responses.device
        )
        if self.is_flow:
            # Flow scores one entry per action (its D-dimensional log-density), not one per dimension.
            teacher_gap = torch.zeros_like(
                batch.batch["old_per_token_log_probs"], dtype=torch.float32
            )
        self._value_diagnostics(batch, metrics, w_opd, valid_mask)
        second_gap = None
        if self.is_flow and "flow_second_x_t" in batch.batch.keys():
            second_gap = (
                batch.batch[OPD_SECOND_RM_SCORES].float()
                if OPD_SECOND_RM_SCORES in batch.batch.keys()
                else torch.zeros_like(teacher_gap)
            )
        if w_opd > 0.0:
            teacher_gap = (
                batch.batch[OPD_TEACHER_SAMPLED_LOG_PROBS].float()
                - batch.batch[OPD_STUDENT_SAMPLED_LOG_PROBS].float()
            )
            # The raw scales that w_rl and w_opd weigh.
            gap_rms = core_algos.masked_rms(
                teacher_gap if second_gap is None else torch.cat([teacher_gap, second_gap], dim=-1),
                valid_mask,
            )
            metrics["critic/advantages/teacher_gap_rms"] = gap_rms
            metrics["critic/advantages/env_rms"] = core_algos.masked_rms(
                batch.batch["advantages"], valid_mask
            )
            if gap_rms > 1e-8:
                # No centering, because the fusion reads the sign of the teacher credit.
                teacher_gap = teacher_gap / gap_rms
                if second_gap is not None:
                    second_gap = second_gap / gap_rms
        fused, fusion_metrics = core_algos.build_fused_advantages(
            batch.batch["advantages"],
            teacher_gap,
            valid_mask,
            w_rl=w_rl,
            w_opd=w_opd,
        )
        if second_gap is not None:
            # Both executed SDE steps take the same fused credit. The mean keeps a decision's
            # credit on one step's scale, so the fusion weights keep their meaning.
            second_fused, second_metrics = core_algos.build_fused_advantages(
                batch.batch["advantages"],
                second_gap,
                valid_mask,
                w_rl=w_rl,
                w_opd=w_opd,
            )
            batch.batch["reopd_second_advantages"] = second_fused / 2.0
            fused = fused / 2.0
            prefix = "critic/advantages/"
            for key, value in second_metrics.items():
                if key.startswith(prefix):
                    metrics[f"{prefix}second_{key[len(prefix):]}"] = value
        batch.batch["fused_advantages"] = fused
        metrics.update(fusion_metrics)
        self._outcome_fusion_metrics(batch, metrics, teacher_gap, w_rl, w_opd, valid_mask)
        if self.is_flow:
            self._denoise_step_fusion_metrics(batch, metrics, teacher_gap, w_rl, w_opd, valid_mask)

    def _denoise_step_fusion_metrics(self, batch, metrics, teacher_gap, w_rl, w_opd, valid_mask):
        """critic/advantages/k{k}/*: the fusion diagnostics on the decisions of each Flow step k.

        The Flow teacher credit scales with the selected denoise step, through its transition std.
        The env advantage is already whitened and the fusion acts per entry, so the
        fusion restricted to one step's decisions reproduces the full fusion there.
        """
        prefix = "critic/advantages/"
        total = int(valid_mask.sum().item())
        for k, mask, count in opd_core_algos.denoise_step_masks(
            batch.batch["flow_denoise_index"], valid_mask,
            self.config.actor_rollout_ref.model.flow_num_steps,
        ):
            _, step_metrics = core_algos.build_fused_advantages(
                batch.batch["advantages"], teacher_gap, mask, w_rl=w_rl, w_opd=w_opd,
            )
            metrics.update({
                f"{prefix}k{k}/{key[len(prefix):]}": value
                for key, value in step_metrics.items() if key.startswith(prefix)
            })
            metrics[f"{prefix}k{k}/decision_frac"] = count / total

    def _outcome_fusion_metrics(self, batch, metrics, teacher_gap, w_rl, w_opd, valid_mask):
        """critic/advantages/{succ,fail}/*: the fusion diagnostics on successful and failed trajectories.

        Each entry is fused from its own terms only, so the fusion restricted to one
        outcome reproduces the full fusion there. An outcome absent from the batch is skipped.
        """
        prefix = "critic/advantages/"
        success = batch.batch["acc"]
        valid = valid_mask.bool()
        total = int(valid.sum().item())
        for name, rows in (("succ", success.bool()), ("fail", ~success.bool())):
            mask = valid & rows.to(valid.device).unsqueeze(-1)
            count = int(mask.sum().item())
            if count == 0:
                continue
            _, outcome_metrics = core_algos.build_fused_advantages(
                batch.batch["advantages"], teacher_gap, mask, w_rl=w_rl, w_opd=w_opd,
            )
            metrics.update({
                f"{prefix}{name}/{key[len(prefix):]}": value
                for key, value in outcome_metrics.items() if key.startswith(prefix)
            })
            metrics[f"{prefix}{name}/decision_frac"] = count / total

    def _prepare_training_batch(self, batch, metrics):
        step = self.reopd_step
        w_rl, w_opd = self.fusion_weights.weights(step)
        opd_enabled = w_opd > 0.0

        with Timer(name="teacher", text="{name}: {seconds:.1f} seconds") as timer:
            if opd_enabled:
                # Sampled snapshots are already carried by the rollout batch:
                # use the original rollout scores without another student RPC.
                batch = batch.union(
                    OPDTrainer._student_score_inputs(batch, "token_sample", self.action_mode)
                )
                teacher_out = self.teacher_wg.compute_teacher_score(batch)
                batch = batch.union(teacher_out)
                gap_metrics = opd_core_algos.sampled_teacher_gap_metrics(
                    batch.batch[OPD_STUDENT_SAMPLED_LOG_PROBS],
                    batch.batch[OPD_TEACHER_SAMPLED_LOG_PROBS],
                    self._decision_mask(batch),
                )
                if self.is_flow:
                    gap_metrics["opd/snapshot_logprob_abs_error"] = (
                        opd_core_algos.snapshot_logprob_abs_error(
                            batch.batch[OPD_STUDENT_SAMPLED_LOG_PROBS],
                            batch.batch["old_per_token_log_probs"],
                            self._decision_mask(batch),
                        )
                    )
                    gap_metrics.update(opd_core_algos.flow_teacher_gap_metrics(
                        batch.batch[OPD_TEACHER_SAMPLED_LOG_PROBS].float()
                        - batch.batch[OPD_STUDENT_SAMPLED_LOG_PROBS].float(),
                        batch.batch[OPD_TRANSITION_MEAN],
                        batch.batch[OPD_TEACHER_TRANSITION_MEAN],
                        batch.batch[OPD_TRANSITION_STD],
                        batch.batch["flow_denoise_index"],
                        self._decision_mask(batch),
                        self.config.actor_rollout_ref.model.flow_num_steps,
                    ))
                    if OPD_SECOND_RM_SCORES in batch.batch.keys():
                        second_metrics = opd_core_algos.flow_teacher_gap_metrics(
                            batch.batch[OPD_SECOND_RM_SCORES],
                            batch.batch[OPD_SECOND_TRANSITION_MEAN],
                            batch.batch[OPD_SECOND_TEACHER_TRANSITION_MEAN],
                            batch.batch[OPD_SECOND_TRANSITION_STD],
                            batch.batch["flow_second_denoise_index"],
                            self._decision_mask(batch),
                            self.config.actor_rollout_ref.model.flow_num_steps,
                        )
                        gap_metrics.update({f"second_{key}": value for key, value in second_metrics.items()})
                for key, value in gap_metrics.items():
                    metrics["train_reward/" + key] = value
        metrics["timing/reward_model"] = timer.last

        with Timer(name="adv", text="{name}: {seconds:.1f} seconds") as timer:
            reward_tensor_dict, reward_metrics = self.reward_fn(batch)
            for key, value in reward_metrics.items():
                metrics["train_reward/" + key] = value
            for key, value in reward_tensor_dict.items():
                batch.batch[key] = value
            batch.batch["token_level_scores"] = reward_tensor_dict["all"]
            batch.batch["token_level_rewards"] = reward_tensor_dict["all"]

            batch = compute_advantage(
                batch,
                self.config.algorithm.gamma,
                self.config.algorithm.lam,
                adv_estimator=self.config.algorithm.adv_estimator,
                config=self.config,
            )
            rl_advantages = batch.batch["advantages"].clone()
            env_returns = batch.batch["returns"].clone()
            valid_mask = self._decision_mask(batch)
            batch.batch["rl_advantages"] = rl_advantages
            batch.batch["env_returns"] = env_returns

            self._fuse_advantages(batch, metrics, w_rl, w_opd, valid_mask)

            torch.testing.assert_close(batch.batch["returns"], env_returns)

            batch.meta_info["temperature"] = float(
                self.config.actor_rollout_ref.rollout.temperature
            )
            batch.meta_info["value_loss_weight"] = float(
                self.config.reopd.value_loss_weight
            )
            self.reopd_step += 1
        metrics["timing/adv"] = timer.last
        return batch
