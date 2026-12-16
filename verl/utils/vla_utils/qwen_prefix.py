"""Action-independent Qwen observation prefixes.

Flow builds these inside its top-level model forward so the shared backbone
computations remain in one FSDP parameter lifetime.
"""

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class QwenPrefixFeatures:
    """Backbone cache and token features shared by action policies."""
    condition_states: torch.Tensor
    condition_mask: torch.Tensor
    past_key_values: Any
    rope_deltas: torch.Tensor | None
    value_hidden: torch.Tensor | None = None
    sequence_attention_mask: torch.Tensor | None = None
    action_hidden: torch.Tensor | None = None


def pool_prefix_value(features: QwenPrefixFeatures, choice: str) -> torch.Tensor:
    """Select the requested value feature without pooling padded tokens."""
    hidden, mask = features.condition_states, features.condition_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("Every prefix must contain a visible token.")
    if choice == "masked_mean":
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(1) / weights.sum(1)
    if choice == "prompt_last":
        positions = torch.arange(mask.shape[1], device=mask.device)[None, :]
        indices = positions.masked_fill(~mask, -1).amax(1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]
    if choice == "action_mean" and features.action_hidden is not None:
        return features.action_hidden.mean(1)
    raise ValueError(f"Unsupported prefix value choice: {choice!r}.")


def _split_flow_suffix(outputs, flow_suffix_embeds):
    """Separate joint action features and restore any retained prefix cache."""
    hidden = outputs.last_hidden_state
    if flow_suffix_embeds is None:
        return hidden, None
    suffix_length = flow_suffix_embeds.shape[1]
    if outputs.past_key_values is not None:
        outputs.past_key_values.crop(outputs.past_key_values.get_seq_length() - suffix_length)
    return hidden[:, :-suffix_length], hidden[:, -suffix_length:]


def build_qwen_prefix(model, *, input_ids, attention_mask, pixel_values=None,
                      image_grid_thw=None, attn_mode="separate", use_cache=True,
                      flow_suffix_embeds=None, **kwargs):
    """Prefill observations/text, optionally processing a joint Flow suffix."""
    outputs = model.model(
        input_ids=input_ids, attention_mask=attention_mask,
        pixel_values=pixel_values, image_grid_thw=image_grid_thw,
        action_length=0, use_cache=use_cache, return_dict=True,
        flow_suffix_embeds=flow_suffix_embeds,
        attn_mode=attn_mode, **kwargs,
    )
    hidden, suffix_hidden = _split_flow_suffix(outputs, flow_suffix_embeds)
    if hidden.shape[:2] != attention_mask.shape:
        raise ValueError("Qwen prefix mask does not match its hidden states.")
    return QwenPrefixFeatures(
        condition_states=hidden, condition_mask=attention_mask.bool(),
        past_key_values=outputs.past_key_values, rope_deltas=outputs.rope_deltas,
        sequence_attention_mask=attention_mask, action_hidden=suffix_hidden,
    )

