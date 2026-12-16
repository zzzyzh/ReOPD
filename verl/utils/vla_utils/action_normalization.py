"""Shared action-normalization metadata and NumPy transforms."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np


BOUNDS = "bounds"
BOUNDS_Q99 = "bounds_q99"
SUPPORTED_NORMALIZATION_TYPES = (BOUNDS, BOUNDS_Q99)


def resolve_action_normalization(
    action_stats: Mapping[str, Any],
    *,
    context: str = "action statistics",
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve statistics into ``(type, mask, low, high)``.

    Statistics written before normalization metadata was introduced default to
    ``bounds_q99``. This preserves the token semantics of existing LIBERO
    checkpoints.
    """

    normalization_type = str(action_stats.get("normalization_type", BOUNDS_Q99))
    if normalization_type == BOUNDS:
        low_key, high_key = "min", "max"
    elif normalization_type == BOUNDS_Q99:
        low_key, high_key = "q01", "q99"
    else:
        raise ValueError(
            f"Unsupported normalization_type={normalization_type!r} in {context}; "
            f"expected one of {SUPPORTED_NORMALIZATION_TYPES}."
        )

    missing = [key for key in ("mask", low_key, high_key) if key not in action_stats]
    if missing:
        raise KeyError(
            f"Missing {missing} in {context} for "
            f"normalization_type={normalization_type!r}."
        )

    mask = np.asarray(action_stats["mask"], dtype=bool)
    low = np.asarray(action_stats[low_key], dtype=np.float32)
    high = np.asarray(action_stats[high_key], dtype=np.float32)
    if mask.ndim != 1 or low.ndim != 1 or high.ndim != 1:
        raise ValueError(
            f"{context} must contain flat vectors; got mask={mask.shape}, "
            f"{low_key}={low.shape}, {high_key}={high.shape}."
        )
    if mask.shape != low.shape or mask.shape != high.shape:
        raise ValueError(
            f"{context} vectors must have identical shapes; got mask={mask.shape}, "
            f"{low_key}={low.shape}, {high_key}={high.shape}."
        )
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError(f"{context} contains non-finite {low_key}/{high_key} values.")

    invalid = mask & (high < low)
    if np.any(invalid):
        indices = np.flatnonzero(invalid).tolist()
        raise ValueError(
            f"{context} has {high_key} < {low_key} at normalized dimensions {indices}."
        )

    return normalization_type, mask, low, high


def ensure_action_normalization_compatible(
    normalization_type: str,
    *,
    expected_type: Optional[str] = None,
    checkpoint_type: Optional[str] = None,
    context: str = "action normalization",
) -> None:
    """Reject platform/statistics or checkpoint/statistics semantic mismatches."""

    if normalization_type not in SUPPORTED_NORMALIZATION_TYPES:
        raise ValueError(
            f"Unsupported normalization_type={normalization_type!r} in {context}."
        )
    if expected_type is not None and normalization_type != expected_type:
        raise ValueError(
            f"{context} does not match the robot platform: "
            f"expected={expected_type!r}, statistics={normalization_type!r}."
        )
    if checkpoint_type is not None and normalization_type != checkpoint_type:
        raise ValueError(
            f"Checkpoint/action-statistics normalization mismatch in {context}: "
            f"checkpoint={checkpoint_type!r}, statistics={normalization_type!r}."
        )


def _validate_action_array(
    actions: np.ndarray,
    mask: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    action_array = np.asarray(actions)
    mask_array = np.asarray(mask, dtype=bool)
    low_array = np.asarray(low, dtype=np.float32)
    high_array = np.asarray(high, dtype=np.float32)
    if action_array.ndim == 0:
        raise ValueError(f"{context} must have an action dimension.")
    if not (mask_array.ndim == low_array.ndim == high_array.ndim == 1):
        raise ValueError(f"{context} mask/low/high must be flat vectors.")
    if not (mask_array.shape == low_array.shape == high_array.shape):
        raise ValueError(f"{context} mask/low/high must have identical shapes.")
    if action_array.shape[-1] != mask_array.size:
        raise ValueError(
            f"{context} action dimension={action_array.shape[-1]} does not match "
            f"statistics dimension={mask_array.size}."
        )
    return action_array, mask_array, low_array, high_array


def normalize_actions(
    actions: np.ndarray,
    mask: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    clip: bool = True,
) -> np.ndarray:
    """Map masked physical action dimensions to ``[-1, 1]``."""

    action_array, mask_array, low_array, high_array = _validate_action_array(
        actions, mask, low, high, context="normalize_actions"
    )
    scaled = 2.0 * (action_array - low_array) / (high_array - low_array + 1e-8) - 1.0
    if clip:
        scaled = np.clip(scaled, -1.0, 1.0)
    normalized = np.where(mask_array, scaled, action_array)
    return normalized.astype(np.result_type(action_array.dtype, np.float32), copy=False)


def binarize_gripper_actions(actions: np.ndarray) -> np.ndarray:
    """Binarize the known LIBERO/ALOHA gripper dimensions without changing arms."""

    action_array = np.asarray(actions).copy()
    if action_array.ndim == 0:
        raise ValueError("binarize_gripper_actions must have an action dimension.")
    action_dim = action_array.shape[-1]
    if action_dim in (7, 14):
        action_array[..., 6] = (action_array[..., 6] >= 0.5).astype(action_array.dtype)
    if action_dim == 14:
        action_array[..., 13] = (action_array[..., 13] >= 0.5).astype(action_array.dtype)
    return action_array


def unnormalize_actions(
    normalized_actions: np.ndarray,
    mask: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """Map masked normalized dimensions back to physical action units."""

    action_array, mask_array, low_array, high_array = _validate_action_array(
        normalized_actions, mask, low, high, context="unnormalize_actions"
    )
    physical = 0.5 * (action_array + 1.0) * (high_array - low_array) + low_array
    actions = np.where(mask_array, physical, action_array)
    return actions.astype(np.result_type(action_array.dtype, np.float32), copy=False)
