"""Shared VLA runtime helpers."""

from . import qwen_oft
from .action_modes import (
    FLOW_ACTION_MODE,
    OFT_ACTION_MODE,
    QWEN_FLOW_VLA,
    is_flow_action_mode,
    validate_vla_action_mode,
)


def _matches(module, model_name=None, vla_name=None, model_family=None):
    return (
        model_name == module.MODEL_NAME
        or vla_name == module.VLA_NAME
        or model_family == module.MODEL_FAMILY
    )


def get_vla_module(model_name=None, vla_name=None, model_family=None):
    if (vla_name or model_family) == QWEN_FLOW_VLA:
        from . import qwen_flow
        if model_name not in (None, qwen_flow.MODEL_NAME):
            raise ValueError(f"Unsupported Flow backbone: {model_name!r}.")
        return qwen_flow
    for module in (qwen_oft,):
        if _matches(module, model_name=model_name, vla_name=vla_name, model_family=model_family):
            return module
    raise ValueError(
        "Unsupported VLA identifiers: "
        f"model_name={model_name}, vla_name={vla_name}, model_family={model_family}"
    )


def get_image_resize_size(model_name=None, vla_name=None, model_family=None):
    return get_vla_module(
        model_name=model_name,
        vla_name=vla_name,
        model_family=model_family,
    ).get_image_resize_size(
        model_name=model_name,
        vla_name=vla_name,
        model_family=model_family,
    )


def get_action_normalization_type(model_name=None, vla_name=None, model_family=None, robot_platform=None):
    return get_vla_module(
        model_name=model_name,
        vla_name=vla_name,
        model_family=model_family,
    ).get_action_normalization_type(robot_platform=robot_platform)


def get_state_normalization_type(model_name=None, vla_name=None, model_family=None, robot_platform=None):
    return get_vla_module(
        model_name=model_name,
        vla_name=vla_name,
        model_family=model_family,
    ).get_state_normalization_type(robot_platform=robot_platform)


def get_action_proprio_normalization_type(model_name=None, vla_name=None, model_family=None, robot_platform=None):
    """Compatibility alias for callers that used the combined historical name."""
    return get_action_normalization_type(
        model_name=model_name,
        vla_name=vla_name,
        model_family=model_family,
        robot_platform=robot_platform,
    )


def is_qwen_oft(model_name=None, vla_name=None, model_family=None):
    if (vla_name or model_family) == QWEN_FLOW_VLA:
        return False
    return _matches(qwen_oft, model_name=model_name, vla_name=vla_name, model_family=model_family)
