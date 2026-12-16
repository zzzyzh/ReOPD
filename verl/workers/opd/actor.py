"""Data-parallel actor update owned by OPD."""

import contextlib
from collections import defaultdict

import torch

from verl import DataProto
from verl.trainer.opd import core_algos
from verl.trainer.opd.contracts import (
    OPD_SECOND_STUDENT_LOG_PROBS,
    OPD_STUDENT_SAMPLED_LOG_PROBS,
    OPD_UNION_ACTION_IDS,
    OPD_UNION_STUDENT_LOG_PROBS,
    OPD_UNION_VALID_MASK,
)
from verl.utils.py_functional import append_to_dict
from verl.workers.actor.dp_rob import RobDataParallelPPOActor, FlowPPOActor, _flow_chunk_ranges
from verl.utils.fsdp_utils import clip_grad_norm_mixed_


class OPDRewardWeightMixin:
    """Candidate reward weights shared by the OFT and Flow OPD actors."""

    @staticmethod
    def _compute_reward_weights(student_logp, teacher_logp, valid_mask, weight_mode):
        if weight_mode == 'student_p':
            log_probs = student_logp
        elif weight_mode == 'teacher_p':
            log_probs = teacher_logp
        elif weight_mode == 'none':
            log_probs = torch.zeros_like(student_logp)
        else:
            raise ValueError(f'Unknown reward_weight_mode: {weight_mode}')
        log_probs = torch.where(
            valid_mask, log_probs, torch.full_like(log_probs, -float('inf'))
        )
        weights = torch.exp(log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True))
        return torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)


class RobDataParallelOPDActor(OPDRewardWeightMixin, RobDataParallelPPOActor):
    """OFT student actor with policy-only OPD updates."""

    # Snapshot, replay, candidate and teacher likelihoods are all normalized in
    # float32 over bf16 logits (same as Rethinking-OPD): top-k OPD sums
    # probabilities from the student/teacher union, and bf16 normalization can
    # push that retained mass above one after exponentiation.
    action_logprob_dtype = torch.float32

    def __init__(self, *args, opd_config, **kwargs):
        super().__init__(*args, **kwargs)
        if self.is_flow:
            raise ValueError('OPD only supports OFT action heads.')
        tokenizer_vocab = self.processor.tokenizer.get_vocab()
        self.action_0_id = tokenizer_vocab['<action_0>']
        self.opd_config = opd_config

    def publish_sampled_snapshot(self, data: DataProto):
        """Use the sampled rollout likelihood as the frozen student snapshot."""
        if int(self.opd_config.top_k) == 0:
            data.batch[OPD_STUDENT_SAMPLED_LOG_PROBS] = data.batch["old_per_token_log_probs"].detach()
            data.batch["response_action_idx"] = data.batch["responses"] - self.action_0_id

    def _assemble_topk_rm_scores(
        self,
        strategy,
        reward_weight_mode,
        student_ids,
        student_logp,
        teacher_on_student,
        teacher_ids,
        teacher_logp,
        overlap_mask,
        teacher_in_student_mask,
        student_on_teacher,
    ):
        union_ids = None
        union_logp = None
        if strategy == 'only_stu':
            kl_value = student_logp - teacher_on_student
            valid_mask = torch.ones_like(student_logp, dtype=torch.bool)
            weights = self._compute_reward_weights(
                student_logp, teacher_on_student, valid_mask, reward_weight_mode
            )
            rm_scores = -kl_value * weights
            union_ids = student_ids
            union_logp = student_logp
        elif strategy == 'only_tch':
            kl_value = student_on_teacher - teacher_logp
            valid_mask = torch.ones_like(student_on_teacher, dtype=torch.bool)
            weights = self._compute_reward_weights(
                student_on_teacher, teacher_logp, valid_mask, reward_weight_mode
            )
            rm_scores = -kl_value * weights
            union_ids = teacher_ids
            union_logp = student_on_teacher
        elif strategy == 'intersection':
            intersection_mask = overlap_mask.bool()
            valid_mask = intersection_mask
            kl_value = torch.where(
                intersection_mask,
                student_logp - teacher_on_student,
                torch.zeros_like(student_logp),
            )
            weights = self._compute_reward_weights(
                student_logp, teacher_on_student, valid_mask, reward_weight_mode
            )
            rm_scores = -kl_value * weights
            union_ids = student_ids
            union_logp = student_logp
        elif strategy == 'union':
            union_ids = torch.cat([student_ids, teacher_ids], dim=-1)
            student_union = torch.cat([student_logp, student_on_teacher], dim=-1)
            teacher_union = torch.cat([teacher_on_student, teacher_logp], dim=-1)
            valid_mask = torch.cat(
                [
                    torch.ones_like(student_ids, dtype=torch.bool),
                    ~teacher_in_student_mask.bool(),
                ],
                dim=-1,
            )
            kl_value = torch.where(
                valid_mask, student_union - teacher_union, torch.zeros_like(student_union)
            )
            weights = self._compute_reward_weights(
                student_union, teacher_union, valid_mask, reward_weight_mode
            )
            rm_scores = -kl_value * weights
            union_logp = student_union
        else:
            raise ValueError(f'Unknown top_k_strategy: {strategy}')
        return (
            rm_scores,
            valid_mask,
            kl_value,
            union_ids,
            union_logp,
        )

    def compute_distillation_reward(self, data: DataProto):
        self.actor_module.eval()
        strategy = self.opd_config.top_k_strategy
        reward_weight_mode = self.opd_config.reward_weight_mode
        top_k = int(self.opd_config.top_k)
        if top_k == 0:
            raise ValueError(
                'Candidate distillation scoring requires opd.top_k > 0; the '
                'sampled-action objective takes rm_scores straight from the teacher.'
            )
        temperature = data.meta_info['temperature']
        device = torch.cuda.current_device()

        student_ids = data.batch['student_top_k_action_ids'].to(device)
        student_logp = data.batch['student_top_k_log_probs'].to(device)
        teacher_on_student = data.batch['teacher_on_student_log_probs'].to(device)
        teacher_ids = data.batch['teacher_top_k_action_ids'].to(device)
        teacher_logp = data.batch['teacher_top_k_log_probs'].to(device)
        overlap_mask = data.batch['overlap_mask'].to(device)
        teacher_in_student = data.batch['teacher_in_student_mask'].to(device)

        student_on_teacher = None
        if strategy in ('only_tch', 'union'):
            keys = ['responses', 'input_ids', 'attention_mask', 'pixel_values', 'finish_step']
            if 'image_grid_thw' in data.batch.keys():
                keys.append('image_grid_thw')
            micro_batch = data.select(batch_keys=keys).batch
            results = []
            offset = 0
            for current in micro_batch.split(data.meta_info['micro_batch_size']):
                size = current['responses'].size(0)
                with torch.no_grad():
                    output = self._forward_micro_batch(
                        current,
                        temperature=temperature,
                        top_k=top_k,
                        target_action_ids=teacher_ids[offset:offset + size],
                    )
                results.append(output['target_log_probs'])
                offset += size
            student_on_teacher = torch.concat(results, dim=0)

        (
            rm_scores,
            valid_mask,
            kl_value,
            union_ids,
            union_logp,
        ) = self._assemble_topk_rm_scores(
            strategy,
            reward_weight_mode,
            student_ids,
            student_logp,
            teacher_on_student,
            teacher_ids,
            teacher_logp,
            overlap_mask,
            teacher_in_student,
            student_on_teacher,
        )
        result = {
            OPD_UNION_ACTION_IDS: union_ids,
            OPD_UNION_VALID_MASK: valid_mask.float(),
            OPD_UNION_STUDENT_LOG_PROBS: union_logp,
            'opd_kl_val': kl_value,
            'rm_scores': rm_scores,
        }
        if strategy == 'intersection':
            result['opd_empty_intersection_mask'] = (
                ~overlap_mask.bool().any(dim=-1)
            ).float()
        return result


    def update_policy(self, data: DataProto):
        """Update the one OPD objective selected by ``resolve_opd_mode``."""

        self.actor_module.train()
        if self.config.use_dynamic_bsz:
            raise ValueError('OPD currently requires actor.use_dynamic_bsz=False.')
        if self.config.ppo_micro_batch_size != 1:
            raise ValueError('OPD requires one trajectory per rank.')
        if self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size != 0:
            raise ValueError('OPD mini batch must be divisible by micro batch size.')

        self.gradient_accumulation = (
            self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        )
        temperature = data.meta_info['temperature']
        mode = core_algos.resolve_opd_mode(self.opd_config.top_k)

        keys = [
            'responses', 'input_ids', 'attention_mask', 'pixel_values',
            'advantages', 'finish_step', 'image_grid_thw',
        ]
        if mode == 'token_sample':
            keys.extend(['response_action_idx', OPD_STUDENT_SAMPLED_LOG_PROBS])
        elif mode == 'token_topk':
            keys.extend([
                OPD_UNION_ACTION_IDS, OPD_UNION_STUDENT_LOG_PROBS, OPD_UNION_VALID_MASK,
            ])
        else:
            raise ValueError(f'Unsupported OPD mode: {mode}')
        missing = [key for key in keys if key not in data.batch.keys()]
        if missing:
            raise KeyError(f'OPD update batch is missing keys: {missing}')
        batch = data.select(batch_keys=keys).batch

        metrics = {}
        for mini_batch in batch.split(self.config.ppo_mini_batch_size):
            micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)
            self.actor_optimizer.zero_grad()
            self.value_head_optimizer.zero_grad()
            for micro_batch in micro_batches:
                micro_batch = micro_batch.cuda()
                batch_size, trajectory_length = micro_batch['responses'].shape[:2]
                if batch_size != 1:
                    raise ValueError(f'OPD expects one trajectory per rank, got {batch_size}.')
                finish_step = torch.ceil(
                    micro_batch['finish_step'] / self.config.action_chunks_len
                ).long()
                steps = torch.arange(
                    trajectory_length, device=micro_batch['responses'].device
                )
                response_mask = steps.unsqueeze(0) < finish_step.unsqueeze(1)
                response_mask_sum = response_mask.sum()
                if response_mask_sum.item() == 0:
                    raise ValueError('OPD batch contains no valid trajectory steps.')

                def flatten(key):
                    tensor = micro_batch[key]
                    return tensor.reshape(
                        batch_size * trajectory_length, *tensor.shape[2:]
                    )

                input_ids = flatten('input_ids')
                attention_mask = flatten('attention_mask')
                pixel_values = flatten('pixel_values')
                image_grid_thw = flatten('image_grid_thw')
                responses = flatten('responses')
                advantages = micro_batch['advantages']

                candidate_ids = None
                candidate_old = None
                candidate_mask = None
                if mode == 'token_sample':
                    candidate_ids = flatten('response_action_idx').unsqueeze(-1)
                    candidate_old = micro_batch[
                        OPD_STUDENT_SAMPLED_LOG_PROBS
                    ].unsqueeze(-1)
                elif mode == 'token_topk':
                    candidate_ids = flatten(OPD_UNION_ACTION_IDS)
                    candidate_old = micro_batch[OPD_UNION_STUDENT_LOG_PROBS]
                    candidate_mask = micro_batch[OPD_UNION_VALID_MASK]

                loss_info = {
                    'actor/loss': 0.0,
                    'actor/action_pg_loss': 0.0,
                    'actor/action_pg_clipfrac': 0.0,
                    'actor/action_ppo_kl': 0.0,
                    'actor/opd_pg_loss': 0.0,
                    'actor/opd_pg_clipfrac': 0.0,
                    'actor/opd_ppo_kl': 0.0,
                }

                chunk_size = int(self.config.traj_mini_batch_size)
                if trajectory_length % chunk_size != 0:
                    raise ValueError(
                        'trajectory length must be divisible by traj_mini_batch_size'
                    )
                for start in range(0, trajectory_length, chunk_size):
                    end = start + chunk_size
                    output = self._forward_micro_batch_update(
                        input_ids=input_ids[start:end],
                        attention_mask=attention_mask[start:end],
                        pixel_values=pixel_values[start:end],
                        responses=responses[start:end],
                        temperature=temperature,
                        image_grid_thw=image_grid_thw[start:end],
                        target_action_ids=(
                            None if candidate_ids is None else candidate_ids[start:end]
                        ),
                    )
                    candidate_logp = output[2]
                    step_mask = response_mask[:, start:end]
                    slice_weight = step_mask.sum() / response_mask_sum

                    if mode == 'token_sample':
                        action_loss, action_clipfrac, action_kl = (
                            core_algos.compute_candidate_policy_loss(
                                candidate_old[:, start:end],
                                candidate_logp,
                                advantages[:, start:end].unsqueeze(-1),
                                step_mask,
                                self.config.clip_ratio_high,
                                self.config.clip_ratio_low,
                            )
                        )
                    elif mode == 'token_topk':
                        action_loss, action_clipfrac, action_kl = (
                            core_algos.compute_candidate_policy_loss(
                                candidate_old[:, start:end],
                                candidate_logp,
                                advantages[:, start:end],
                                step_mask,
                                self.config.clip_ratio_high,
                                self.config.clip_ratio_low,
                                candidate_mask=candidate_mask[:, start:end],
                            )
                        )
                    action_loss = action_loss * slice_weight
                    action_clipfrac = action_clipfrac * slice_weight
                    action_kl = action_kl * slice_weight
                    policy_loss = action_loss

                    (policy_loss / self.gradient_accumulation).backward()
                    loss_info['actor/loss'] += policy_loss.detach().item()
                    loss_info['actor/action_pg_loss'] += action_loss.detach().item()
                    loss_info['actor/action_pg_clipfrac'] += action_clipfrac.detach().item()
                    loss_info['actor/action_ppo_kl'] += action_kl.detach().item()
                    loss_info['actor/opd_pg_loss'] += action_loss.detach().item()
                    loss_info['actor/opd_pg_clipfrac'] += action_clipfrac.detach().item()
                    loss_info['actor/opd_ppo_kl'] += action_kl.detach().item()

                append_to_dict(metrics, loss_info)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {'actor/grad_norm': grad_norm.detach().item()})
            torch.cuda.empty_cache()

        self.actor_optimizer.zero_grad()
        self.value_head_optimizer.zero_grad()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics


class FlowDataParallelOPDActor(OPDRewardWeightMixin, FlowPPOActor):
    """Policy-only Flow distillation on saved SDE transitions, independent of OFT."""

    def __init__(self, *args, opd_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.opd_config = opd_config
        self.opd_mode = core_algos.resolve_opd_mode(
            opd_config.top_k, self.config.action_mode,
        )

    def _replay_inputs(self, batch):
        """Flatten decision axes without treating continuous responses as token IDs."""
        names = ["input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                 "flow_x_t", "flow_x_next", "flow_denoise_index"]
        if "flow_second_x_t" in batch.keys():
            names += ["flow_second_x_t", "flow_second_x_next", "flow_second_denoise_index"]
        return {name: batch[name].flatten(0, 1) for name in names}

    def _replay_policy(self, inputs):
        """Expose differentiable means from one root forward."""
        from verl.utils.vla_utils.qwen_flow import replay_qwen_flow_policy

        inputs = dict(inputs)
        inputs["denoise_index"] = inputs.pop("flow_denoise_index")
        if "flow_second_denoise_index" in inputs:
            inputs["second_denoise_index"] = inputs.pop("flow_second_denoise_index")
        ids = inputs["input_ids"]
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
            outputs = replay_qwen_flow_policy(
                self.actor_module, **inputs, runtime_config=self.flow_runtime,
                compute_values=False, return_transition=True,
                attn_mode=self.config.attn_mode, value_choice=self.config.value_choice,
            )
        logp, _, _, transition = outputs[:4]
        return logp, transition, outputs[4] if len(outputs) > 4 else None

    def update_policy(self, data: DataProto):
        """Apply sampled token credit on the executed SDE steps, without a critic.

        As in OFT OPD and Flow RL, each trajectory averages its valid decisions and
        the trajectories of a mini batch are averaged (FSDP averages across ranks).
        """
        if int(self.config.ppo_micro_batch_size) != 1:
            raise ValueError("Flow OPD requires one trajectory per micro batch.")
        self.actor_module.train()
        device = next(self.actor_module.parameters()).device
        metrics = {}
        step_stats = core_algos.DenoiseStepAverages()
        for mini_batch in self._iter_minibatches(data.batch):
            self.actor_optimizer.zero_grad(set_to_none=True)
            micro_batches = mini_batch.split(1)
            steps = mini_batch["responses"].shape[1]
            loss_info = defaultdict(float)
            for micro_index, micro in enumerate(micro_batches):
                micro = micro.to(device)
                inputs = self._replay_inputs(micro)
                valid = torch.arange(steps, device=device)[None] < torch.ceil(
                    micro["finish_step"] / self.config.action_chunks_len
                ).long()[:, None]
                denominator = valid.sum().clamp_min(1).float() * len(micro_batches)
                for start, end in _flow_chunk_ranges(steps, int(self.config.traj_mini_batch_size)):
                    last = micro_index == len(micro_batches) - 1 and end == steps
                    no_sync = getattr(self.actor_module, "no_sync", None)
                    defer = self.config.get("accumulation_no_sync", False) and not last
                    sync = no_sync() if defer and no_sync is not None else contextlib.nullcontext()
                    # Keep padded forwards/backwards on every rank in the same order.
                    with sync:
                        replay = {name: value[start:end] for name, value in inputs.items()}
                        current, _, second = self._replay_policy(replay)
                        mask = valid[:, start:end]
                        old = micro[OPD_STUDENT_SAMPLED_LOG_PROBS][:, start:end]
                        parts = [(slice(None), "flow_denoise_index")]
                        if second is not None:
                            parts = [(slice(0, old.shape[-1]), "flow_denoise_index"),
                                     (slice(old.shape[-1], None), "flow_second_denoise_index")]
                            current = torch.cat([current, second[0]], dim=-1)
                            old = torch.cat([old, micro[OPD_SECOND_STUDENT_LOG_PROBS][:, start:end]], dim=-1)
                        current = current.unsqueeze(0)
                        old = old.detach()
                        advantage = micro["advantages"][:, start:end].detach()
                        weight = mask.sum() / denominator
                        extra = {}
                        # The singleton candidate axis uses the shared token loss,
                        # which bounds log ratios before exponentiation.
                        action_loss, clipfrac, kl = core_algos.compute_candidate_policy_loss(
                            old.unsqueeze(-1), current.unsqueeze(-1), advantage.unsqueeze(-1),
                            mask, self.config.clip_ratio_high, self.config.clip_ratio_low,
                        )
                        # The mean over the steps keeps a decision's credit on one step's scale.
                        action_loss = action_loss / len(parts)
                        with torch.no_grad():
                            for part, name in parts:
                                for k, selected, count in core_algos.denoise_step_masks(
                                    replay[name].unsqueeze(0), mask, self.flow_runtime.num_steps,
                                ):
                                    _, step_clipfrac, step_kl = core_algos.compute_candidate_policy_loss(
                                        old[..., part].unsqueeze(-1), current[..., part].detach().unsqueeze(-1),
                                        advantage[..., part].unsqueeze(-1), selected,
                                        self.config.clip_ratio_high, self.config.clip_ratio_low,
                                    )
                                    step_stats.add(k, count, clipfrac=step_clipfrac.item(), ppo_kl=step_kl.item())
                        loss = action_loss
                        (loss * weight).backward()
                        extra.update(loss=loss, action_pg_loss=action_loss,
                                     action_pg_clipfrac=clipfrac, action_ppo_kl=kl,
                                     opd_pg_loss=action_loss, opd_pg_clipfrac=clipfrac, opd_ppo_kl=kl)
                        for name, value in extra.items():
                            loss_info[f"actor/{name}"] += (value * weight).detach().item()
            grad_norm = clip_grad_norm_mixed_(self.actor_module, self.config.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite Flow OPD gradient norm.")
            self.actor_optimizer.step()
            loss_info["actor/grad_norm"] = grad_norm.detach().item()
            append_to_dict(metrics, loss_info)
        append_to_dict(metrics, step_stats.metrics("actor"))
        self.actor_optimizer.zero_grad(set_to_none=True)
        return metrics
