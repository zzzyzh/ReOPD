"""Minimal reward aggregation and diagnostics for standard OPD."""

import torch

from verl import DataProto
from verl.trainer.opd import core_algos
from verl.trainer.opd.contracts import (
    OPD_STUDENT_SAMPLED_LOG_PROBS,
    OPD_TEACHER_SAMPLED_LOG_PROBS,
    OPD_TEACHER_TRANSITION_MEAN,
    OPD_TRANSITION_MEAN,
    OPD_TRANSITION_STD,
    OPD_UNION_VALID_MASK,
)
from verl.trainer.robot_reward import RobotRewardManagerBase


class OPDRewardManager(RobotRewardManagerBase):
    @staticmethod
    def _masked_mean(values, mask):
        expanded = mask.expand_as(values).float()
        denominator = expanded.sum()
        if denominator.item() == 0:
            return 0.0
        return ((values * expanded).sum() / denominator).item()

    def __call__(self, data: DataProto):
        verifier_reward, valid_length, reward_metrics = self._verifier_rewards(data)
        if 'rm_scores' not in data.batch.keys():
            raise ValueError('OPD teacher scoring did not produce rm_scores.')
        rm_scores = data.batch['rm_scores']
        reward_tensors = {'gt_scores': verifier_reward, 'rm_scores': rm_scores}

        trajectory_length = rm_scores.shape[1]
        steps = torch.arange(trajectory_length, device=rm_scores.device)
        step_mask = (
            steps.unsqueeze(0) < valid_length.to(rm_scores.device).unsqueeze(1)
        ).float()
        # Padding decisions still carry teacher scores, so every diagnostic below has
        # to be masked; a raw mean would mix them into the reported statistics.
        trailing_step_mask = step_mask.reshape(
            step_mask.shape + (1,) * (rm_scores.dim() - step_mask.dim())
        )
        reward_metrics['opd/rm_scores_mean'] = self._masked_mean(
            rm_scores, trailing_step_mask
        )
        reward_metrics['opd/rm_scores_abs_mean'] = self._masked_mean(
            rm_scores.abs(), trailing_step_mask
        )
        reward_metrics.update(core_algos.sampled_teacher_gap_metrics(
            data.batch[OPD_STUDENT_SAMPLED_LOG_PROBS],
            data.batch[OPD_TEACHER_SAMPLED_LOG_PROBS],
            step_mask,
        ))
        if OPD_TRANSITION_STD in data.batch.keys() and 'old_per_token_log_probs' in data.batch.keys():
            reward_metrics['opd/snapshot_logprob_abs_error'] = core_algos.snapshot_logprob_abs_error(
                data.batch[OPD_STUDENT_SAMPLED_LOG_PROBS],
                data.batch['old_per_token_log_probs'],
                step_mask,
            )
        if OPD_TEACHER_TRANSITION_MEAN in data.batch.keys():
            reward_metrics.update(core_algos.flow_teacher_gap_metrics(
                rm_scores,
                data.batch[OPD_TRANSITION_MEAN],
                data.batch[OPD_TEACHER_TRANSITION_MEAN],
                data.batch[OPD_TRANSITION_STD],
                data.batch['flow_denoise_index'],
                step_mask,
                self.config.actor_rollout_ref.model.flow_num_steps,
            ))

        if OPD_UNION_VALID_MASK in data.batch.keys() and 'opd_kl_val' in data.batch.keys():
            candidate_step_mask = step_mask.view(
                rm_scores.size(0), trajectory_length, 1, 1
            )
            valid = data.batch[OPD_UNION_VALID_MASK]
            kl_value = data.batch['opd_kl_val']
            valid_step_mask = valid * candidate_step_mask
            reward_metrics['opd/kl_mean'] = self._masked_mean(
                kl_value, valid_step_mask
            )
            reward_metrics['opd/kl_abs_mean'] = self._masked_mean(
                kl_value.abs(), valid_step_mask
            )
            candidate_count = valid.sum(dim=-1)
            reward_metrics['opd/num_valid_candidates'] = self._masked_mean(
                candidate_count,
                step_mask.view(rm_scores.size(0), trajectory_length, 1),
            )
            if 'overlap_mask' in data.batch.keys():
                reward_metrics['opd/overlap_ratio'] = self._masked_mean(
                    data.batch['overlap_mask'], candidate_step_mask
                )
            if 'teacher_in_student_mask' in data.batch.keys():
                reward_metrics['opd/teacher_in_student_ratio'] = self._masked_mean(
                    data.batch['teacher_in_student_mask'], candidate_step_mask
                )
            if 'opd_empty_intersection_mask' in data.batch.keys():
                reward_metrics['opd/empty_intersection_ratio'] = self._masked_mean(
                    data.batch['opd_empty_intersection_mask'],
                    step_mask.unsqueeze(-1),
                )
        reward = rm_scores
        if self.config.opd.use_task_rewards and self.config.verifier.reward_coef != 0:
            task_reward = verifier_reward
            while task_reward.dim() < reward.dim():
                task_reward = task_reward.unsqueeze(-1)
            if (
                OPD_UNION_VALID_MASK in data.batch.keys()
                and reward.shape == data.batch[OPD_UNION_VALID_MASK].shape
            ):
                task_reward = task_reward * data.batch[OPD_UNION_VALID_MASK]
            reward = reward + self.config.verifier.reward_coef * task_reward
            reward_metrics['verifier'] = verifier_reward.sum(dim=1).mean().item()
        reward_tensors['all'] = reward
        masked_scores = rm_scores * trailing_step_mask
        reward_metrics['reward_all'] = masked_scores.reshape(
            rm_scores.shape[0], -1
        ).sum(dim=-1).mean().item()
        return reward_tensors, reward_metrics
