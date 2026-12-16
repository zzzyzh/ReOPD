"""ODE and SDE inference for pi0.5's noise-to-action velocity field.

SFT fits the same velocity field for both solvers. SDE follows RLinf's
``sample_mean_var_val`` transition, including its correction to the drift.
"""

import math
from collections.abc import Callable

import torch


FLOW_SAMPLING_METHODS = ("flow_ode", "flow_sde")


def validate_flow_sampling(num_steps: int, method: str, noise_level: float) -> None:
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}.")
    if method not in FLOW_SAMPLING_METHODS:
        raise ValueError(f"Unsupported flow sampling method {method!r}; expected {FLOW_SAMPLING_METHODS}.")
    if not math.isfinite(noise_level) or noise_level < 0:
        raise ValueError(f"SDE noise level must be finite and nonnegative, got {noise_level}.")


def flow_transition(
    actions: torch.Tensor,
    velocity: torch.Tensor,
    *,
    step: int,
    num_steps: int,
    method: str,
    noise_level: float,
) -> tuple[torch.Tensor, float]:
    """Return transition mean and scalar standard deviation (not variance)."""
    validate_flow_sampling(num_steps, method, noise_level)
    if not 0 <= step < num_steps:
        raise ValueError(f"step must be in [0, {num_steps}), got {step}.")
    delta = 1.0 / num_steps
    timestep = 1.0 - step * delta
    actions, velocity = actions.float(), velocity.float()
    mean = actions - delta * velocity
    if method == "flow_ode" or noise_level == 0:
        return mean, 0.0

    # RLinf replaces the singular denominator at t=1 with the next grid time.
    # At the first step this denominator is delta, including the N=1 case.
    denominator = delta if step == 0 else step * delta
    sigma_squared = noise_level ** 2 * timestep / denominator
    x1_prediction = actions + (1.0 - timestep) * velocity
    mean = mean - sigma_squared * delta / (2.0 * timestep) * x1_prediction
    return mean, math.sqrt(delta * sigma_squared)


@torch.no_grad()
def integrate_flow(
    predict_velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, int, int],
    device: torch.device,
    *,
    num_steps: int = 5,
    sampling_method: str = "flow_ode",
    sde_noise_level: float = 0.5,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    validate_flow_sampling(num_steps, sampling_method, sde_noise_level)
    if noise is None:
        actions = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    else:
        if tuple(noise.shape) != shape:
            raise ValueError(f"noise must have shape {shape}, got {tuple(noise.shape)}.")
        actions = noise.to(device=device, dtype=torch.float32).clone()
    if not torch.isfinite(actions).all():
        raise ValueError("Initial flow noise must contain only finite values.")

    for step in range(num_steps):
        timestep = torch.full(
            (shape[0],), 1.0 - step / num_steps, device=device, dtype=torch.float32
        )
        velocity = predict_velocity(actions, timestep).float()
        if tuple(velocity.shape) != shape or not torch.isfinite(velocity).all():
            raise FloatingPointError(f"Invalid flow velocity at {sampling_method} step {step}.")
        actions, std = flow_transition(
            actions, velocity, step=step, num_steps=num_steps,
            method=sampling_method, noise_level=sde_noise_level,
        )
        # Do not advance the generator for ODE or zero-noise SDE.
        if std != 0:
            actions = actions + std * torch.randn(
                shape, device=device, dtype=torch.float32, generator=generator
            )
    if not torch.isfinite(actions).all():
        raise FloatingPointError("Flow sampler produced non-finite actions.")
    return actions


def build_action_position_ids(
    *,
    prefix_length: int,
    horizon: int,
    batch_size: int,
    rope_deltas: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Match Qwen3-VL cached decode mRoPE positions without inspecting a 4D mask."""
    if prefix_length <= 0:
        raise ValueError(f"prefix_length must be positive, got {prefix_length}.")
    if horizon <= 0 or batch_size <= 0:
        raise ValueError(
            f"horizon and batch_size must be positive, got {horizon} and {batch_size}."
        )
    if rope_deltas is None:
        raise ValueError("Qwen prefix output is missing rope_deltas.")

    deltas = rope_deltas.to(device=device, dtype=torch.long)
    if deltas.numel() == 1:
        deltas = deltas.reshape(1).expand(batch_size)
    else:
        deltas = deltas.reshape(deltas.shape[0], -1)
        if deltas.shape[1] != 1:
            raise ValueError(
                f"rope_deltas must contain one delta per sample, got {tuple(rope_deltas.shape)}."
            )
        deltas = deltas[:, 0]
        if deltas.shape[0] != batch_size:
            raise ValueError(
                f"rope_deltas batch size must be {batch_size}, got {deltas.shape[0]}."
            )

    positions = torch.arange(
        prefix_length,
        prefix_length + horizon,
        dtype=torch.long,
        device=device,
    )[None, :]
    positions = positions + deltas[:, None]
    return positions.unsqueeze(0).expand(3, -1, -1)
