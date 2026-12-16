"""Qwen-OFT runtime constants shared by robot rollout/training code."""

import os

MODEL_NAME = "qwen3_vl"
VLA_NAME = "qwen-oft"
MODEL_FAMILY = VLA_NAME

DEFAULT_ROBOT_PLATFORM = "LIBERO"

ROBOT_CONSTANTS = {
    "LIBERO": {
        "image_resize_size": 224,
        "num_actions_chunk": 8,
        "action_dim": 7,
        "proprio_dim": 8,
        "action_normalization_type": "bounds_q99",
        "state_normalization_type": "bounds_q99",
    },
    "ALOHA": {
        "image_resize_size": 256,
        "num_actions_chunk": 25,
        "action_dim": 14,
        "proprio_dim": 16,
        "action_normalization_type": "bounds",
        "state_normalization_type": "bounds_q99",
    },
}

ROBOT_PLATFORM = os.environ.get("ROBOT_PLATFORM", DEFAULT_ROBOT_PLATFORM).upper()


def get_robot_platform():
    return os.environ.get("ROBOT_PLATFORM", ROBOT_PLATFORM).upper()


def get_robot_constants(robot_platform=None):
    robot_platform = (robot_platform or get_robot_platform()).upper()
    if robot_platform not in ROBOT_CONSTANTS:
        raise ValueError(f"Unsupported robot platform for Qwen-OFT: {robot_platform}")
    return ROBOT_CONSTANTS[robot_platform]


LIBERO_IMAGE_RESIZE_SIZE = ROBOT_CONSTANTS["LIBERO"]["image_resize_size"]

NUM_ACTIONS_CHUNK = ROBOT_CONSTANTS["LIBERO"]["num_actions_chunk"]
ACTION_DIM = ROBOT_CONSTANTS["LIBERO"]["action_dim"]
PROPRIO_DIM = ROBOT_CONSTANTS["LIBERO"]["proprio_dim"]
ACTION_PROPRIO_NORMALIZATION_TYPE = ROBOT_CONSTANTS["LIBERO"]["action_normalization_type"]


def is_qwen_oft(model_name=None, vla_name=None, model_family=None):
    return (
        model_name == MODEL_NAME
        or vla_name == VLA_NAME
        or model_family == MODEL_FAMILY
    )


def get_image_resize_size(model_name=None, vla_name=None, model_family=None):
    if is_qwen_oft(model_name=model_name, vla_name=vla_name, model_family=model_family):
        return get_robot_constants()["image_resize_size"]
    raise ValueError(
        "Unexpected Qwen-OFT model identifiers: "
        f"model_name={model_name}, vla_name={vla_name}, model_family={model_family}"
    )


def get_action_normalization_type(robot_platform=None):
    return get_robot_constants(robot_platform)["action_normalization_type"]


def get_state_normalization_type(robot_platform=None):
    return get_robot_constants(robot_platform)["state_normalization_type"]


def get_action_proprio_normalization_type(robot_platform=None):
    """Compatibility alias; action and state normalization are now distinct."""
    return get_action_normalization_type(robot_platform)
