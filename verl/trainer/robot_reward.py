"""Reward/verifier managers shared by robot training entrypoints."""

import torch

from verl import DataProto


class RobotRewardManagerBase:
    def __init__(self, num_examine, config):
        self.num_examine = num_examine
        self.config = config

    def verify(self, data):
        completes = data.batch['complete'].tolist()
        batch_size = data.batch['responses'].size(0)
        if len(completes) != batch_size:
            raise ValueError('Completion count does not match rollout batch size.')
        scores = [float(item) for item in completes]
        formats = [1.0] * len(completes)
        device = data.batch['responses'].device
        data.batch['acc'] = torch.tensor(scores, dtype=torch.float32, device=device)
        data.batch['format_correctness'] = torch.tensor(
            formats, dtype=torch.float32, device=device
        )
        reward_metrics = {'all': data.batch['acc'].mean().item()}
        format_metrics = {'all': data.batch['format_correctness'].mean().item()}
        reward_format_metrics = {'all': data.batch['acc'].mean().item()}
        return scores, reward_metrics, format_metrics, reward_format_metrics

    def _verifier_rewards(self, data: DataProto):
        reward_metrics = {}
        verifier_reward = torch.zeros_like(
            data.batch['responses'][..., 0], dtype=torch.float32
        )
        valid_length = torch.ceil(
            data.batch['finish_step']
            / self.config.actor_rollout_ref.model.action_chunks_len
        )
        if 'acc' in data.batch:
            verifier_scores = data.batch['acc'].cpu().numpy().tolist()
        else:
            verifier_scores, metrics, _, _ = self.verify(data)
            reward_metrics.update(metrics)
        for index in range(verifier_reward.shape[0]):
            final_step = (valid_length[index] - 1).long()
            if final_step < 0 or final_step >= verifier_reward.shape[1]:
                raise ValueError(
                    f'Invalid final reward step {final_step} for {verifier_reward.shape}.'
                )
            verifier_reward[index, final_step] += verifier_scores[index]
        return verifier_reward, valid_length, reward_metrics


class RLRewardManager(RobotRewardManagerBase):
    """Sparse task reward used by robot RL."""

    def __call__(self, data: DataProto):
        verifier_reward, _, reward_metrics = self._verifier_rewards(data)
        reward = torch.zeros_like(verifier_reward)
        if self.config.verifier.reward_coef != 0:
            reward_metrics['verifier'] = verifier_reward.sum(dim=1).mean().item()
            reward += self.config.verifier.reward_coef * verifier_reward
        reward_metrics['reward_all'] = reward.sum(dim=-1).mean(dim=0).item()
        return {'gt_scores': verifier_reward, 'all': reward}, reward_metrics

