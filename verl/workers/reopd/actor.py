"""Actor update on environment advantages fused with executed-bin teacher credit."""

import contextlib
from collections import defaultdict
import math

import torch

from verl import DataProto
from verl.trainer.opd import core_algos as opd_core_algos
from verl.trainer.ppo import core_algos as ppo_core_algos
from verl.trainer.reopd import core_algos as reopd_core_algos
from verl.utils.fsdp_utils import clip_grad_norm_mixed_
from verl.utils.py_functional import append_to_dict
from verl.workers.actor.dp_rob import _flow_chunk_ranges
from verl.workers.opd.actor import FlowDataParallelOPDActor, RobDataParallelOPDActor


class RobDataParallelReOPDActor(RobDataParallelOPDActor):
    """Action-only actor: one PPO clip on the fused advantages of the executed bins."""

    def update_policy(self, data: DataProto):
        self.actor_module.train()
        if self.config.use_dynamic_bsz:
            raise ValueError("ReOPD requires actor.use_dynamic_bsz=False.")
        if self.config.ppo_micro_batch_size != 1:
            raise ValueError("ReOPD requires one trajectory per rank.")
        if self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size != 0:
            raise ValueError("ReOPD mini batch must be divisible by micro batch size.")

        self.gradient_accumulation = (
            self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        )
        temperature = data.meta_info["temperature"]
        value_loss_weight = float(data.meta_info.get("value_loss_weight", 1.0))

        keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "pixel_values",
            "old_per_token_log_probs",
            "returns",
            "old_values",
            "finish_step",
            "image_grid_thw",
            "fused_advantages",
        ]
        missing = [key for key in keys if key not in data.batch.keys()]
        if missing:
            raise KeyError(f"ReOPD batch is missing keys: {missing}")
        batch = data.select(batch_keys=keys).batch

        metrics = {}
        for mini_batch in batch.split(self.config.ppo_mini_batch_size):
            micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)
            self.actor_optimizer.zero_grad()
            self.value_head_optimizer.zero_grad()

            for micro_batch in micro_batches:
                micro_batch = micro_batch.cuda()
                batch_size, trajectory_length = micro_batch["responses"].shape[:2]
                if batch_size != 1:
                    raise ValueError(
                        f"ReOPD expects one trajectory per rank, got {batch_size}."
                    )
                finish_step = torch.ceil(
                    micro_batch["finish_step"] / self.config.action_chunks_len
                ).long()
                steps = torch.arange(
                    trajectory_length, device=micro_batch["responses"].device
                )
                response_mask = steps.unsqueeze(0) < finish_step.unsqueeze(1)
                response_mask_sum = response_mask.sum()
                if response_mask_sum.item() == 0:
                    raise ValueError("ReOPD batch has no valid decisions.")

                def flatten(key):
                    tensor = micro_batch[key]
                    return tensor.reshape(
                        batch_size * trajectory_length, *tensor.shape[2:]
                    )

                input_ids = flatten("input_ids")
                attention_mask = flatten("attention_mask")
                pixel_values = flatten("pixel_values")
                image_grid_thw = flatten("image_grid_thw")
                responses = flatten("responses")
                old_per_token = micro_batch["old_per_token_log_probs"]
                fused_advantages = micro_batch["fused_advantages"]
                returns = micro_batch["returns"]
                old_values = micro_batch["old_values"]

                loss_info = {
                    "actor/loss": 0.0,
                    "actor/value_loss": 0.0,
                    "actor/value_weighted_loss": 0.0,
                    "actor/value_clipfrac": 0.0,
                    "actor/action_pg_loss": 0.0,
                    "actor/action_pg_clipfrac": 0.0,
                    "actor/action_ppo_kl": 0.0,
                    "actor/fused_pos_clipfrac": 0.0,
                    "actor/fused_neg_clipfrac": 0.0,
                }

                chunk_size = int(self.config.traj_mini_batch_size)
                if trajectory_length % chunk_size != 0:
                    raise ValueError(
                        "trajectory length must be divisible by traj_mini_batch_size"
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
                    )
                    value_preds = output[1]
                    current_per_token = output[3]
                    step_mask = response_mask[:, start:end]
                    slice_weight = step_mask.sum() / response_mask_sum
                    old_slice = old_per_token[:, start:end]

                    action_loss, fused_info = (
                        reopd_core_algos.compute_fused_policy_loss(
                            old_slice,
                            current_per_token,
                            fused_advantages[:, start:end],
                            step_mask,
                            clip_ratio_high=self.config.clip_ratio_high,
                            clip_ratio_low=self.config.clip_ratio_low,
                            chunk_action_dim=int(self.config.action_token_len),
                            average_actions=True,
                        )
                    )
                    action_clipfrac = fused_info["clipfrac"]
                    action_kl = fused_info["ppo_kl"]
                    value_loss, value_clipfrac = ppo_core_algos.compute_value_loss(
                        vpreds=value_preds,
                        returns=returns[:, start:end],
                        values=old_values[:, start:end],
                        eos_mask=step_mask,
                        high_clip_ratio=self.config.clip_ratio_high,
                        low_clip_ratio=self.config.clip_ratio_low,
                    )

                    action_loss = action_loss * slice_weight
                    action_clipfrac = action_clipfrac * slice_weight
                    action_kl = action_kl * slice_weight
                    value_loss = value_loss * slice_weight
                    value_clipfrac = value_clipfrac * slice_weight
                    for name in ("pos_clipfrac", "neg_clipfrac"):
                        loss_info[f"actor/fused_{name}"] += (
                            fused_info[name].item() * slice_weight.item()
                        )

                    total_loss = action_loss + value_loss_weight * value_loss
                    (total_loss / self.gradient_accumulation).backward()

                    loss_info["actor/loss"] += total_loss.detach().item()
                    loss_info["actor/value_loss"] += value_loss.detach().item()
                    loss_info["actor/value_weighted_loss"] += (
                        value_loss.detach().item() * value_loss_weight
                    )
                    loss_info["actor/value_clipfrac"] += value_clipfrac.detach().item()
                    loss_info["actor/action_pg_loss"] += action_loss.detach().item()
                    loss_info["actor/action_pg_clipfrac"] += (
                        action_clipfrac.detach().item()
                    )
                    loss_info["actor/action_ppo_kl"] += action_kl.detach().item()

                append_to_dict(metrics, loss_info)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
            torch.cuda.empty_cache()

        self.actor_optimizer.zero_grad()
        self.value_head_optimizer.zero_grad()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics


class FlowDataParallelReOPDActor(FlowDataParallelOPDActor):
    """Flow action-only actor: PPO clips on the fused advantages of the executed SDE transitions.

    The H entries are the actions of the stored SDE transition, one log-density
    (over D dims) each. They are already actions, so there is one ratio per action
    whichever side leads, and entry losses are summed per decision.
    The teacher gap and PPO denominator both use the sampled rollout likelihood.
    The update follows FlowPPOActor: one trajectory per rank, every padded slice
    replayed in the same order on every rank,
    and per-trajectory decision means. With w_opd = 0 it is Flow PPO on w_rl * A. With two
    executed transitions, each has its own per-action ratios.
    """

    def _forward_flow_two_steps(self, inputs):
        """Replay both executed transitions and the value in one root forward."""
        from verl.utils.vla_utils.qwen_flow import replay_qwen_flow_policy

        inputs = dict(inputs)
        inputs["denoise_index"] = inputs.pop("flow_denoise_index")
        inputs["second_denoise_index"] = inputs.pop("flow_second_denoise_index")
        ids = inputs["input_ids"]
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
            log_probs, values, _, velocity, (second_log_probs, _) = replay_qwen_flow_policy(
                self.actor_module, **inputs, runtime_config=self.flow_runtime,
                compute_values=True,
                attn_mode=self.config.attn_mode, value_choice=self.config.value_choice,
            )
        return log_probs, values, velocity, second_log_probs

    def update_policy(self, data: DataProto):
        self.actor_module.train()
        self.actor_module.value_head.train()
        if int(self.config.ppo_micro_batch_size) != 1:
            raise ValueError("ReOPD requires one trajectory per rank.")
        value_loss_weight = float(data.meta_info.get("value_loss_weight", 1.0))
        keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "flow_x_t",
            "flow_x_next",
            "flow_denoise_index",
            "old_log_probs",
            "old_per_token_log_probs",
            "fused_advantages",
            "returns",
            "old_values",
            "finish_step",
        ]
        two_steps = "reopd_second_advantages" in data.batch.keys()
        if two_steps:
            keys += ["flow_second_x_t", "flow_second_x_next", "flow_second_denoise_index",
                     "flow_second_log_probs", "reopd_second_advantages"]
        missing = [key for key in keys if key not in data.batch.keys()]
        if missing:
            raise KeyError(f"Flow ReOPD batch is missing keys: {missing}")
        batch = data.select(batch_keys=keys).batch
        device = next(self.actor_module.parameters()).device
        chunk_size = int(self.config.traj_mini_batch_size)

        metrics = {}
        step_stats = opd_core_algos.DenoiseStepAverages()
        for mini_batch in self._iter_minibatches(batch):
            micro_batches = mini_batch.split(1)
            self.actor_optimizer.zero_grad()
            self.value_head_optimizer.zero_grad()

            for micro_index, micro in enumerate(micro_batches):
                micro = micro.to(device)
                steps = micro["responses"].shape[1]
                response_mask = torch.arange(steps, device=device)[None] < torch.ceil(
                    micro["finish_step"] / self.config.action_chunks_len
                ).long()[:, None]
                response_mask_sum = response_mask.sum().clamp_min(1)
                ppo_core_algos.check_joint_action_log_probs(
                    micro["old_log_probs"], micro["old_per_token_log_probs"]
                )
                inputs = self._replay_inputs(micro)
                loss_info = defaultdict(float)
                for name in ("min", "max"):
                    loss_info[f"actor/flow_log_ratio_{name}"] = math.nan
                    loss_info[f"actor/flow_ratio_{name}"] = math.nan

                for start, end in _flow_chunk_ranges(steps, chunk_size):
                    last = micro_index == len(micro_batches) - 1 and end == steps
                    no_sync = getattr(self.actor_module, "no_sync", None)
                    defer = self.config.get("accumulation_no_sync", False) and not last
                    sync = no_sync() if defer and no_sync is not None else contextlib.nullcontext()
                    # Keep padded forwards/backwards on every rank in the same order.
                    with sync:
                        replay = {name: value[start:end] for name, value in inputs.items()}
                        if two_steps:
                            current, value_preds, velocity, second_current = self._forward_flow_two_steps(replay)
                        else:
                            current, value_preds, velocity = self._forward_flow_update(**replay)
                        current = current.unsqueeze(0)
                        mask = response_mask[:, start:end]
                        old = micro["old_per_token_log_probs"][:, start:end]
                        advantages = micro["fused_advantages"][:, start:end]
                        action_loss, fused_info = reopd_core_algos.compute_fused_policy_loss(
                            old,
                            current,
                            advantages,
                            mask,
                            clip_ratio_high=self.config.clip_ratio_high,
                            clip_ratio_low=self.config.clip_ratio_low,
                            chunk_action_dim=1,
                            average_actions=False,
                        )
                        value_loss, value_clipfrac = ppo_core_algos.compute_value_loss(
                            vpreds=value_preds.unsqueeze(0),
                            returns=micro["returns"][:, start:end],
                            values=micro["old_values"][:, start:end],
                            eos_mask=mask,
                            high_clip_ratio=self.config.clip_ratio_high,
                            low_clip_ratio=self.config.clip_ratio_low,
                        )
                        weight = mask.sum() / response_mask_sum
                        second_loss = torch.zeros_like(action_loss)
                        if two_steps:
                            second_loss, second_info = reopd_core_algos.compute_fused_policy_loss(
                                micro["flow_second_log_probs"][:, start:end],
                                second_current.unsqueeze(0),
                                micro["reopd_second_advantages"][:, start:end],
                                mask,
                                clip_ratio_high=self.config.clip_ratio_high,
                                clip_ratio_low=self.config.clip_ratio_low,
                                chunk_action_dim=1,
                                average_actions=False,
                            )
                        slice_loss = action_loss + second_loss + value_loss_weight * value_loss
                        (slice_loss * weight / len(micro_batches)).backward()

                    with torch.no_grad():
                        slice_weight = weight.item()
                        for name, value in (
                            ("loss", slice_loss),
                            ("value_loss", value_loss),
                            ("value_weighted_loss", value_loss * value_loss_weight),
                            ("value_clipfrac", value_clipfrac),
                            ("action_pg_loss", action_loss),
                            ("action_pg_clipfrac", fused_info["clipfrac"]),
                            ("action_ppo_kl", fused_info["ppo_kl"]),
                            ("fused_pos_clipfrac", fused_info["pos_clipfrac"]),
                            ("fused_neg_clipfrac", fused_info["neg_clipfrac"]),
                        ):
                            loss_info[f"actor/{name}"] += value.item() * slice_weight
                        if two_steps:
                            for name, value in (
                                ("second_pg_loss", second_loss),
                                ("second_pg_clipfrac", second_info["clipfrac"]),
                                ("second_ppo_kl", second_info["ppo_kl"]),
                                ("second_pos_clipfrac", second_info["pos_clipfrac"]),
                                ("second_neg_clipfrac", second_info["neg_clipfrac"]),
                            ):
                                loss_info[f"actor/{name}"] += value.item() * slice_weight
                        if not mask.any():
                            continue
                        self._flow_ratio_diagnostics(
                            loss_info, old, current.detach(), velocity, mask, slice_weight
                        )
                        index = inputs["flow_denoise_index"][start:end].unsqueeze(0)
                        for k, selected, count in opd_core_algos.denoise_step_masks(
                            index, mask, self.flow_runtime.num_steps
                        ):
                            _, info = reopd_core_algos.compute_fused_policy_loss(
                                old,
                                current.detach(),
                                advantages,
                                selected,
                                clip_ratio_high=self.config.clip_ratio_high,
                                clip_ratio_low=self.config.clip_ratio_low,
                                chunk_action_dim=1,
                                average_actions=False,
                            )
                            step_stats.add(k, count, clipfrac=info["clipfrac"].item(),
                                           ppo_kl=info["ppo_kl"].item())
                            entries = selected.unsqueeze(-1).expand_as(advantages)
                            for sign, name in ((1, "fused_pos_clipfrac"), (-1, "fused_neg_clipfrac")):
                                signed = int((entries & (sign * advantages > 0)).sum().item())
                                if signed:
                                    step_stats.add(k, signed, **{name: info[name[len("fused_"):]].item()})

                for name in ("min", "max"):
                    for key in (f"actor/flow_log_ratio_{name}", f"actor/flow_ratio_{name}"):
                        if not math.isfinite(loss_info[key]):
                            loss_info[key] = 0.0
                append_to_dict(metrics, loss_info)

            grad_norm = clip_grad_norm_mixed_(self.actor_module, self.config.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite Flow ReOPD gradient norm.")
            self.actor_optimizer.step()
            self.value_head_optimizer.step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
            torch.cuda.empty_cache()

        append_to_dict(metrics, step_stats.metrics("actor"))
        self.actor_optimizer.zero_grad()
        self.value_head_optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        torch.cuda.empty_cache()
        return metrics

    def _flow_ratio_diagnostics(self, loss_info, old, current, velocity, mask, slice_weight):
        """actor/flow_* as in FlowPPOActor, one ratio per action, on valid decisions."""
        old, current = old[mask].float(), current[mask].float()
        log_ratio = current - old
        ratio = log_ratio.exp()
        for name, value in (
            ("flow_old_logprob_mean", old.mean()),
            ("flow_new_logprob_mean", current.mean()),
            ("flow_log_ratio_mean", log_ratio.mean()),
            ("flow_ratio_mean", ratio.mean()),
            ("flow_velocity_norm", velocity.float().norm(dim=-1).mean()),
            ("flow_finite_fraction", torch.isfinite(current).float().mean()),
        ):
            loss_info[f"actor/{name}"] += value.item() * slice_weight
        for name, value in (("log_ratio", log_ratio), ("ratio", ratio)):
            low, high = loss_info[f"actor/flow_{name}_min"], loss_info[f"actor/flow_{name}_max"]
            loss_info[f"actor/flow_{name}_min"] = min(value.min().item(), low) if math.isfinite(low) else value.min().item()
            loss_info[f"actor/flow_{name}_max"] = max(value.max().item(), high) if math.isfinite(high) else value.max().item()
