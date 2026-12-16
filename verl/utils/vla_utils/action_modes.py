"""Canonical VLA family and action-mode validation."""

from __future__ import annotations

from typing import Any


QWEN_FLOW_VLA = "qwen-flow"
QWEN_OFT_VLA = "qwen-oft"

OFT_ACTION_MODE = "oft"
FLOW_ACTION_MODE = "flow"
VLA_ACTION_MODES = {QWEN_OFT_VLA: OFT_ACTION_MODE, QWEN_FLOW_VLA: FLOW_ACTION_MODE}


def _config_value(config_or_value: Any, name: str, default: Any = None) -> Any:
    if isinstance(config_or_value, str):
        return config_or_value if name == "action_mode" else default
    if hasattr(config_or_value, "get"):
        return config_or_value.get(name, default)
    return getattr(config_or_value, name, default)


def is_flow_action_mode(config_or_action_mode: Any) -> bool:
    """Return whether a config/value selects the Flow action head."""
    action_mode = _config_value(
        config_or_action_mode,
        "action_mode",
        OFT_ACTION_MODE,
    )
    return action_mode == FLOW_ACTION_MODE


def validate_vla_action_mode(
    vla_name: str | None,
    action_mode: str,
    *,
    model_name: str | None = None,
    model_family: str | None = None,
) -> str:
    """Require the action mode of the VLA family (qwen-oft: oft, qwen-flow: flow) and return it."""
    if model_family is not None and vla_name is not None and model_family != vla_name:
        raise ValueError(
            f"VLA identifiers disagree: vla={vla_name!r}, model_family={model_family!r}."
        )

    family = vla_name or model_family
    if family not in VLA_ACTION_MODES:
        raise ValueError(f"Unsupported VLA family: {family!r}.")
    expected = VLA_ACTION_MODES[family]
    if action_mode != expected:
        raise ValueError(
            f"vla={family!r} requires action_mode={expected!r}, got {action_mode!r}."
        )
    if family == QWEN_FLOW_VLA and model_name is not None and model_name != "qwen3_vl":
        raise ValueError(
            f"vla={QWEN_FLOW_VLA!r} only supports model_name='qwen3_vl', "
            f"got {model_name!r}."
        )
    return action_mode
