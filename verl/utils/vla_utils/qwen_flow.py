"""Qwen Flow checkpoint assembly, prefix conditioning and fused PPO replay."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from verl.utils.vla_utils.action_modes import QWEN_FLOW_VLA
from verl.utils.vla_utils.flow_matching import (
    FlowRuntimeConfig, replay_flow_transition, predict_flow_transition,
)
from verl.utils.vla_utils.qwen_prefix import (
    QwenPrefixFeatures, build_qwen_prefix, pool_prefix_value,
)
from verl.workers.actor.flow import (
    FLOW_TIME_BETA_ALPHA, FLOW_TIME_BETA_BETA, FLOW_TIME_OFFSET, FLOW_TIME_SCALE,
    FlowAdapter, resolve_flow_config, validate_flow_backbone,
    predict_flow_velocity, _crop_cache,
)
from verl.utils.vla_utils.qwen_oft import (
    get_action_normalization_type, get_state_normalization_type, get_robot_constants,
)

MODEL_NAME = "qwen3_vl"
VLA_NAME = QWEN_FLOW_VLA
MODEL_FAMILY = VLA_NAME
QwenFlowPolicyFeatures = QwenPrefixFeatures


def get_image_resize_size(**kwargs):
    """Use the robot platform's image geometry for Flow preprocessing."""
    return get_robot_constants()["image_resize_size"]


def _qwen_text_hidden_size(model):
    return model.config.text_config.hidden_size


class QwenFlowValueHead(nn.Module):
    """Preserve value_head.mlp.* state keys while exposing direct hidden pooling."""
    def __init__(self, value_head):
        super().__init__()
        if not isinstance(getattr(value_head, "mlp", None), nn.Sequential):
            raise TypeError("Qwen value_head must expose an nn.Sequential mlp.")
        self.mlp = value_head.mlp

    def forward(self, hidden_states):
        return self.mlp(hidden_states)


def _load_bin_state_dict(path: Path) -> dict[str, torch.Tensor]:
    from transformers.modeling_utils import load_state_dict

    return load_state_dict(str(path), map_location="cpu")


def load_flow_action_state_dict(checkpoint_path: str | Path, prefix: str) -> dict[str, torch.Tensor]:
    """Load only the selected action module from single or sharded weights."""
    checkpoint_path = Path(checkpoint_path)
    index_candidates = (
        checkpoint_path / "model.safetensors.index.json",
        checkpoint_path / "pytorch_model.bin.index.json",
    )

    for index_path in index_candidates:
        if not index_path.is_file():
            continue
        with index_path.open("r", encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        flow_weight_map = {
            key: filename
            for key, filename in weight_map.items()
            if key.startswith(prefix)
        }
        if not flow_weight_map:
            raise RuntimeError(
                f"Checkpoint index contains no {prefix}* weights: {index_path}"
            )
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for key, filename in flow_weight_map.items():
            shard_to_keys[filename].append(key)

        state_dict: dict[str, torch.Tensor] = {}
        for filename, keys in shard_to_keys.items():
            shard_path = checkpoint_path / filename
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint shard: {shard_path}")
            if shard_path.suffix == ".safetensors":
                from safetensors import safe_open

                with safe_open(shard_path, framework="pt", device="cpu") as shard:
                    available = set(shard.keys())
                    for key in keys:
                        if key not in available:
                            raise KeyError(f"Weight {key!r} is missing from {shard_path}")
                        state_dict[key.removeprefix(prefix)] = shard.get_tensor(key)
            else:
                shard = _load_bin_state_dict(shard_path)
                for key in keys:
                    if key not in shard:
                        raise KeyError(f"Weight {key!r} is missing from {shard_path}")
                    state_dict[key.removeprefix(prefix)] = shard[key]
        return state_dict

    single_candidates = (
        checkpoint_path / "model.safetensors",
        checkpoint_path / "pytorch_model.bin",
    )
    for weights_path in single_candidates:
        if not weights_path.is_file():
            continue
        state_dict = {}
        if weights_path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(weights_path, framework="pt", device="cpu") as weights:
                for key in weights.keys():
                    if key.startswith(prefix):
                        state_dict[key.removeprefix(prefix)] = weights.get_tensor(key)
        else:
            weights = _load_bin_state_dict(weights_path)
            state_dict = {
                key.removeprefix(prefix): value
                for key, value in weights.items()
                if key.startswith(prefix)
            }
        if not state_dict:
            raise RuntimeError(
                f"Checkpoint contains no {prefix}* weights: {weights_path}"
            )
        return state_dict

    checked = "\n  ".join(
        str(path) for path in (*index_candidates, *single_candidates)
    )
    raise FileNotFoundError(
        f"Could not find checkpoint weights. Checked:\n  {checked}"
    )



def validate_qwen_flow_checkpoint(model_config) -> None:
    """Require a Qwen Flow checkpoint with its saved flow_config."""
    if isinstance(model_config, dict):
        model_config = SimpleNamespace(**model_config)
    family = getattr(model_config, "vla_family", None)
    if family is not None and family != QWEN_FLOW_VLA:
        raise ValueError(f"Not a Qwen Flow checkpoint: vla_family={family!r}.")
    if getattr(model_config, "vla_action_head_type", None) != "flow":
        raise ValueError("Checkpoint requires vla_action_head_type='flow'.")
    if not isinstance(getattr(model_config, "flow_config", None), dict):
        raise ValueError("Checkpoint is missing its saved flow_config.")


def attach_qwen_flow_action_head(
    model, checkpoint_path, runtime_config, *,
    expected_horizon, expected_action_dim, expected_input_model=None,
):
    """Validate SFT metadata and restore all decoder weights before RL wrapping."""
    config = model.config
    validate_qwen_flow_checkpoint(config)
    if getattr(config, "flow_time_direction", None) != "noise_to_action_1_to_0":
        raise ValueError("Checkpoint must use noise_to_action_1_to_0 time direction.")
    expected_time = {
        "flow_time_beta_alpha": FLOW_TIME_BETA_ALPHA,
        "flow_time_beta_beta": FLOW_TIME_BETA_BETA,
        "flow_time_offset": FLOW_TIME_OFFSET, "flow_time_scale": FLOW_TIME_SCALE,
    }
    for name, expected in expected_time.items():
        actual = getattr(config, name, None)
        if actual is None or not math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Checkpoint {name} must be {expected}, got {actual}.")
    checkpoint_input = getattr(config, "vla_input_model", None)
    if expected_input_model is not None and checkpoint_input not in (None, expected_input_model):
        raise ValueError(f"Checkpoint input model {checkpoint_input!r} does not match {expected_input_model!r}.")
    if (getattr(config, "flow_action_horizon", None),
        getattr(config, "flow_action_dim", None)) != (expected_horizon, expected_action_dim):
        raise ValueError("Configured action horizon/dimension does not match the checkpoint.")
    model_dtype = model.get_input_embeddings().weight.dtype
    head_config = resolve_flow_config(
        config.flow_config, hidden_size=_qwen_text_hidden_size(model),
        action_dim=expected_action_dim, horizon=expected_horizon,
    )
    if (head_config.horizon, head_config.action_dim) != (expected_horizon, expected_action_dim):
        raise ValueError("Action module shape does not match checkpoint metadata.")
    action_module = FlowAdapter(head_config)
    action_module.to(dtype=model_dtype)
    validate_flow_backbone(model.model, require_cache=False)
    action_module.load_state_dict(
        load_flow_action_state_dict(checkpoint_path, "flow_adapter."), strict=True,
    )
    model.flow_adapter = action_module
    # Persist the single supported layout without obsolete version metadata.
    config.flow_config = head_config.to_dict()
    if not hasattr(model, "value_head"):
        raise ValueError("Flow RL requires a value_head.")
    if not isinstance(model.value_head, QwenFlowValueHead):
        model.value_head = QwenFlowValueHead(model.value_head)
    config.vla_family = QWEN_FLOW_VLA
    config.vla_action_head_type = "flow"
    config.flow_rl_profile = runtime_config.to_dict()
    return action_module


def enable_full_parameter_training_for_flow(model):
    """Train the vision/text backbone, action decoder and value head together."""
    model.requires_grad_(True)


def forward_qwen_flow_features(model, *, input_ids, attention_mask, pixel_values=None,
                               image_grid_thw=None, attn_mode="separate",
                               value_choice="masked_mean", use_cache=True,
                               flow_suffix_embeds=None):
    """Build the observation conditioning inside the model forward."""
    language_model = model.model.language_model
    if use_cache and language_model.training and bool(getattr(language_model, "gradient_checkpointing", False)):
        raise ValueError("Flow needs a differentiable prefix cache; disable gradient checkpointing.")
    features = build_qwen_prefix(
        model, input_ids=input_ids, attention_mask=attention_mask,
        pixel_values=pixel_values, image_grid_thw=image_grid_thw, attn_mode=attn_mode,
        use_cache=use_cache, flow_suffix_embeds=flow_suffix_embeds,
    )
    features.value_hidden = pool_prefix_value(features, value_choice)
    return features


def build_qwen_flow_condition(model, *, input_ids, attention_mask, pixel_values,
                              image_grid_thw, value_choice="masked_mean", attn_mode="separate"):
    """Expose action-only rollout features through the wrapped model entrypoint."""
    features = model(
        input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
        image_grid_thw=image_grid_thw, return_flow_policy_features=True,
        flow_prefix_options={"value_choice": value_choice, "attn_mode": attn_mode},
    )
    return features, features.condition_mask, features.value_hidden


class QwenFlowVelocity:
    """Bind the checkpoint decoder to one prefix; no trainable module aliases."""
    def __init__(self, model, features):
        self.model, self.features = model, features
        self.module = model.flow_adapter
        self.config = self.module.config

    def __call__(self, noisy_actions, timestep):
        f = self.features
        prefix_length = f.past_key_values.get_seq_length()
        output_cache = None
        try:
            velocity, output_cache = predict_flow_velocity(
                self.model.model, self.module, f.past_key_values, f.condition_mask,
                f.rope_deltas, noisy_actions, timestep,
            )
            return velocity
        finally:
            cache = output_cache if output_cache is not None else f.past_key_values
            _crop_cache(cache, prefix_length)
            f.past_key_values = cache


def build_qwen_flow_velocity(model, features):
    """Bind a prefix to the Qwen action-suffix decoder."""
    return QwenFlowVelocity(model, features)


def forward_qwen_flow_replay(model, *, input_ids, attention_mask, pixel_values=None,
                            image_grid_thw=None, flow_x_t, flow_x_next,
                            denoise_index, runtime_config,
                            compute_values=True, return_transition=False,
                            flow_second_x_t=None, flow_second_x_next=None,
                            second_denoise_index=None, **prefix_options):
    """Replay a policy under root FSDP; OPD can omit values and expose its Gaussian."""
    if isinstance(runtime_config, dict):
        runtime_config = FlowRuntimeConfig(**runtime_config)
    # Replay must take the rollout's exact forward path (prefix KV cache, then
    # one suffix decode at the stored x_t).  A single full-sequence pass over
    # prefix+suffix is numerically different in bf16, which shifts the PPO
    # ratio before any parameter update.  Gradient checkpointing is therefore
    # rejected: the prefix cache must stay differentiable.
    features = forward_qwen_flow_features(
        model, input_ids=input_ids, attention_mask=attention_mask,
        pixel_values=pixel_values, image_grid_thw=image_grid_thw, **prefix_options,
    )
    predict_velocity = build_qwen_flow_velocity(model, features)
    log_probs, velocity = replay_flow_transition(
        predict_velocity, features.condition_states,
        features.condition_mask, flow_x_t, flow_x_next, denoise_index, runtime_config,
    )
    second = None
    if flow_second_x_t is not None:
        second_log_probs, second_velocity = replay_flow_transition(
            predict_velocity, features.condition_states, features.condition_mask,
            flow_second_x_t, flow_second_x_next, second_denoise_index, runtime_config,
        )
        second = (second_log_probs, predict_flow_transition(
            second_velocity, flow_second_x_t, second_denoise_index, method="flow_sde", config=runtime_config,
        ))
    values = model.value_head(features.value_hidden).squeeze(-1).float() if compute_values else None
    result = velocity
    if return_transition:
        result = predict_flow_transition(
            velocity, flow_x_t, denoise_index, method="flow_sde", config=runtime_config,
        )
    outputs = (log_probs, values, features, result)
    return outputs if second is None else outputs + (second,)


def replay_qwen_flow_policy(model, *, input_ids, attention_mask, pixel_values=None,
                           image_grid_thw=None, **replay_options):
    """Enter one root FSDP forward for the complete PPO replay computation."""
    return model(
        input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
        image_grid_thw=image_grid_thw, flow_replay=replay_options,
    )
