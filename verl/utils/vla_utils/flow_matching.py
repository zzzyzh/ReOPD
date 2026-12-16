"""RLinf-compatible Flow-SDE utilities for Qwen action policies.

The v1 policy intentionally assigns PPO probability to one randomly selected
denoising transition. It does not implement a likelihood for the full chain
or for the final environment action marginal.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Literal

import torch


FLOW_SDE_PROFILE = "flow_sde"


@dataclass(frozen=True)
class FlowRuntimeConfig:
    """Launcher settings for a stochastic training step and ODE evaluation."""
    profile: str = FLOW_SDE_PROFILE
    num_steps: int = 5
    noise_level: float = 0.5
    train_method: str = "flow_sde"
    eval_method: str = "flow_ode"
    noise_anneal: bool = False
    ignore_last: bool = False
    safe_get_logprob: bool = False
    denoise_index_scope: str = "batch"
    entropy: float = 0.0
    logprob_reduction: str = "sum_horizon_dim"
    train_expert_only: bool = False

    def __post_init__(self) -> None:
        if self.profile != FLOW_SDE_PROFILE:
            raise ValueError(f"Unsupported Flow profile: {self.profile!r}.")
        if not isinstance(self.num_steps, int) or isinstance(self.num_steps, bool) or self.num_steps < 1:
            raise ValueError("Flow num_steps must be a positive integer.")
        if not math.isfinite(self.noise_level) or self.noise_level <= 0:
            raise ValueError("Flow RL noise_level must be finite and positive.")
        if self.train_method != "flow_sde" or self.eval_method != "flow_ode":
            raise ValueError("The RLinf pi0.5 profile requires train=flow_sde and eval=flow_ode.")
        if self.noise_anneal or self.ignore_last or self.safe_get_logprob:
            raise ValueError("Annealing, ignore_last, and safe log-prob are not supported.")
        if self.denoise_index_scope != "batch":
            raise ValueError("The fixed profile uses one denoise index shared by the rollout batch.")
        if self.entropy != 0.0 or self.logprob_reduction != "sum_horizon_dim":
            raise ValueError("The fixed profile requires zero entropy and sum_horizon_dim log-prob.")
        if self.train_expert_only:
            raise ValueError("The fixed profile trains the full Qwen policy.")

    @classmethod
    def from_profile(cls, profile: str) -> "FlowRuntimeConfig":
        if profile != FLOW_SDE_PROFILE:
            raise ValueError(
                f"Unsupported Flow profile {profile!r}; "
                f"expected {FLOW_SDE_PROFILE!r}."
            )
        return cls(profile=profile)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, config) -> "FlowRuntimeConfig":
        """Read launcher-controlled Flow settings from model, actor or rollout config."""
        def get(name, default):
            return config.get(name, default) if hasattr(config, "get") else getattr(config, name, default)
        return cls(
            profile=get("flow_profile", FLOW_SDE_PROFILE),
            num_steps=get("flow_num_steps", 5),
            noise_level=get("flow_noise_level", 0.5),
            train_method=get("flow_sampling_method", "flow_sde"),
            eval_method=get("flow_eval_sampling_method", "flow_ode"),
        )


@dataclass
class FlowTransition:
    mean: torch.Tensor
    std: torch.Tensor
    timestep: torch.Tensor
    delta: torch.Tensor


@dataclass
class FlowPolicySample:
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    flow_x_t: torch.Tensor | None
    flow_x_next: torch.Tensor | None
    denoise_index: torch.Tensor | None
    old_per_token_log_probs: torch.Tensor | None = None
    transition_mean: torch.Tensor | None = None
    transition_std: torch.Tensor | None = None
    second_x_t: torch.Tensor | None = None
    second_x_next: torch.Tensor | None = None
    second_denoise_index: torch.Tensor | None = None
    second_per_token_log_probs: torch.Tensor | None = None
    second_transition_mean: torch.Tensor | None = None
    second_transition_std: torch.Tensor | None = None


def get_flow_action_config(flow_action_head):
    config = getattr(flow_action_head, "config", None)
    if config is not None:
        return config
    wrapped = getattr(flow_action_head, "_fsdp_wrapped_module", None)
    config = getattr(wrapped, "config", None)
    if config is None:
        raise AttributeError("Flow action head does not expose its configuration.")
    return config


def get_flow_timesteps(
    num_steps: int,
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}.")
    timesteps = torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device, dtype=dtype)
    return torch.cat([timesteps, torch.zeros(1, device=device, dtype=dtype)])


def _normalize_denoise_index(
    denoise_index: int | torch.Tensor,
    batch_size: int,
    num_steps: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(denoise_index, int):
        index = torch.full((batch_size,), denoise_index, dtype=torch.long, device=device)
    else:
        index = denoise_index.to(device=device, dtype=torch.long)
        if index.ndim == 0:
            index = index.expand(batch_size)
        if tuple(index.shape) != (batch_size,):
            raise ValueError(
                f"denoise_index must have shape [{batch_size}], got {tuple(index.shape)}."
            )
    if (index < 0).any() or (index >= num_steps).any():
        raise ValueError(f"denoise_index must lie in [0, {num_steps - 1}].")
    return index


def predict_flow_transition(
    velocity: torch.Tensor,
    x_t: torch.Tensor,
    denoise_index: int | torch.Tensor,
    *,
    method: Literal["flow_ode", "flow_sde"],
    config: FlowRuntimeConfig,
    num_steps: int | None = None,
) -> FlowTransition:
    if velocity.shape != x_t.shape or x_t.ndim != 3:
        raise ValueError(
            "velocity and x_t must share shape [B,H,D], got "
            f"{tuple(velocity.shape)} and {tuple(x_t.shape)}."
        )
    if method not in ("flow_ode", "flow_sde"):
        raise ValueError(f"Unsupported Flow transition method: {method!r}.")
    x_t_float = x_t.float()
    velocity_float = velocity.float()
    batch_size = x_t.shape[0]
    resolved_num_steps = config.num_steps if num_steps is None else num_steps
    index = _normalize_denoise_index(
        denoise_index, batch_size, resolved_num_steps, x_t.device
    )
    timesteps = get_flow_timesteps(resolved_num_steps, x_t.device)
    timestep = timesteps[index]
    delta = timestep - timesteps[index + 1]
    t = timestep[:, None, None]
    dt = delta[:, None, None]

    x0_pred = x_t_float - velocity_float * t
    x1_pred = x_t_float + velocity_float * (1.0 - t)
    x0_weight = 1.0 - (t - dt)

    if method == "flow_ode":
        x1_weight = t - dt
        std = torch.zeros_like(x_t_float)
    else:
        # RLinf replaces the t=1 denominator with the second grid point while
        # preserving the t=1 numerator.
        denom_timesteps = torch.where(timesteps == 1.0, timesteps[1], timesteps)
        sigma_ratio = timesteps / (1.0 - denom_timesteps)
        sigmas = config.noise_level * torch.sqrt(sigma_ratio[:-1])
        sigma = sigmas[index][:, None, None]
        x1_weight = t - dt - sigma.square() * dt / (2.0 * t)
        std = (torch.sqrt(dt) * sigma).expand_as(x_t_float)

    mean = x0_pred * x0_weight + x1_pred * x1_weight
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise FloatingPointError("Flow transition produced non-finite mean/std.")
    return FlowTransition(mean=mean, std=std, timestep=timestep, delta=delta)


def gaussian_log_prob(
    sample: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    if sample.shape != mean.shape or sample.shape != std.shape:
        raise ValueError("sample, mean, and std must have identical shapes.")
    sample = sample.float()
    mean = mean.float()
    std = std.float()
    zero_std = std == 0
    safe_std = torch.where(zero_std, torch.ones_like(std), std)
    log_prob = -torch.log(safe_std) - 0.5 * math.log(2.0 * math.pi)
    log_prob = log_prob - 0.5 * ((sample - mean) / safe_std).square()
    return torch.where(zero_std, torch.zeros_like(log_prob), log_prob)


def flow_token_log_probs(element_log_prob: torch.Tensor) -> torch.Tensor:
    """One token per single-step action: the diagonal Gaussian log-density over its D dims."""
    return element_log_prob.sum(dim=-1)


def replay_flow_transition(
    flow_action_head,
    condition_states: torch.Tensor,
    condition_mask: torch.Tensor,
    flow_x_t: torch.Tensor,
    flow_x_next: torch.Tensor,
    denoise_index: torch.Tensor,
    config: FlowRuntimeConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescore the sampled SDE transition using a differentiable velocity call.

    Returns one log-density per action ``[B, H]`` and the velocity.
    """
    index = _normalize_denoise_index(
        denoise_index, flow_x_t.shape[0], config.num_steps, flow_x_t.device
    )
    timestep = get_flow_timesteps(config.num_steps, flow_x_t.device)[index]
    velocity = flow_action_head(flow_x_t, timestep)
    transition = predict_flow_transition(
        velocity, flow_x_t, index, method="flow_sde", config=config
    )
    element_log_prob = gaussian_log_prob(
        flow_x_next, transition.mean, transition.std
    )
    return flow_token_log_probs(element_log_prob), velocity


@torch.no_grad()
def sample_flow_policy(
    flow_action_head,
    condition_states: torch.Tensor,
    condition_mask: torch.Tensor,
    config: FlowRuntimeConfig,
    *,
    mode: Literal["train", "eval"],
    initial_noise: torch.Tensor | None = None,
    step_noises: torch.Tensor | None = None,
    selected_index: int | None = None,
    eval_num_steps: int | None = None,
    num_sde_steps: int = 1,
) -> FlowPolicySample:
    """Sample num_sde_steps distinct random SDE steps; all other steps use the ODE drift."""
    if mode not in ("train", "eval"):
        raise ValueError(f"mode must be 'train' or 'eval', got {mode!r}.")
    if condition_states.ndim != 3 or condition_mask.shape != condition_states.shape[:2]:
        raise ValueError("condition_states/mask must have shapes [B,S,C] and [B,S].")
    batch_size = condition_states.shape[0]
    head_config = get_flow_action_config(flow_action_head)
    action_shape = (
        batch_size,
        head_config.horizon,
        head_config.action_dim,
    )
    if initial_noise is None:
        x_t = torch.randn(
            action_shape, device=condition_states.device, dtype=torch.float32
        )
    else:
        if tuple(initial_noise.shape) != action_shape:
            raise ValueError(f"initial_noise must have shape {action_shape}.")
        x_t = initial_noise.to(
            device=condition_states.device, dtype=torch.float32
        ).clone()

    if mode == "train":
        if eval_num_steps is not None:
            raise ValueError("eval_num_steps is only valid in eval mode.")
        num_steps = config.num_steps
    else:
        num_steps = config.num_steps if eval_num_steps is None else eval_num_steps
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps <= 0:
            raise ValueError(
                f"eval_num_steps must be a positive integer, got {num_steps!r}."
            )

    if step_noises is not None:
        expected = (num_steps,) + action_shape
        if tuple(step_noises.shape) != expected:
            raise ValueError(f"step_noises must have shape {expected}.")
        step_noises = step_noises.to(
            device=condition_states.device, dtype=torch.float32
        )

    if mode == "train":
        if selected_index is None:
            selected_index = random.randint(0, num_steps - 1)
        if not 0 <= selected_index < num_steps:
            raise ValueError(
                f"selected_index must lie in [0, {num_steps - 1}]."
            )
    elif selected_index is not None:
        raise ValueError("selected_index is only valid in train mode.")
    if num_sde_steps not in (1, 2):
        raise ValueError(f"num_sde_steps must be 1 or 2, got {num_sde_steps!r}.")
    second_index = None
    if mode == "train" and num_sde_steps == 2:
        if num_steps < 2:
            raise ValueError("Two SDE steps need at least two denoise steps.")
        second_index = random.choice([step for step in range(num_steps) if step != selected_index])

    if mode == "eval":
        # Match the Warmup pi0.5 sampler exactly.  In particular, do not draw
        # unused per-step noise for deterministic ODE transitions: those draws
        # would shift the initial noise used by every subsequent policy query.
        dt = -1.0 / float(num_steps)
        for step in range(num_steps):
            timestep = torch.full(
                (batch_size,),
                1.0 + step * dt,
                device=condition_states.device,
                dtype=torch.float32,
            )
            velocity = flow_action_head(x_t, timestep)
            if tuple(velocity.shape) != action_shape:
                raise RuntimeError(
                    f"Flow action head returned shape {tuple(velocity.shape)}, "
                    f"expected {action_shape}."
                )
            velocity = velocity.float()
            if not torch.isfinite(velocity).all():
                raise FloatingPointError(
                    f"Flow action head produced non-finite velocity at Euler step {step}."
                )
            x_t = x_t + dt * velocity

        if not torch.isfinite(x_t).all():
            raise FloatingPointError("Flow policy sampling produced non-finite actions.")
        return FlowPolicySample(
            actions=x_t.float(),
            old_log_probs=torch.zeros(
                batch_size, device=condition_states.device, dtype=torch.float32
            ),
            flow_x_t=None,
            flow_x_next=None,
            denoise_index=None,
        )

    selected_x_t = None
    selected_x_next = None
    selected_element_log_prob = None
    selected_mean = None
    selected_std = None
    second_x_t = second_x_next = second_mean = second_std = second_log_probs = None
    selected_log_prob = torch.zeros(
        batch_size, device=condition_states.device, dtype=torch.float32
    )
    timesteps = get_flow_timesteps(num_steps, condition_states.device)

    for step in range(num_steps):
        timestep = timesteps[step].expand(batch_size)
        velocity = flow_action_head(x_t, timestep)
        method = (
            "flow_sde"
            if mode == "train" and step in (selected_index, second_index)
            else "flow_ode"
        )
        transition = predict_flow_transition(
            velocity,
            x_t,
            step,
            method=method,
            config=config,
            num_steps=num_steps,
        )
        # Match RLinf RNG consumption: draw at every step, including ODE steps.
        step_noise = (
            torch.randn_like(x_t)
            if step_noises is None
            else step_noises[step]
        )
        x_next = transition.mean + step_noise * transition.std
        if step == second_index:
            second_x_t = x_t.clone()
            second_x_next = x_next.clone()
            second_mean = transition.mean.detach()
            second_std = transition.std.detach()
            second_log_probs = flow_token_log_probs(
                gaussian_log_prob(x_next, transition.mean, transition.std)
            ).float()
        elif method == "flow_sde":
            selected_x_t = x_t.clone()
            selected_x_next = x_next.clone()
            selected_mean = transition.mean.detach()
            selected_std = transition.std.detach()
            selected_element_log_prob = gaussian_log_prob(
                x_next, transition.mean, transition.std
            )
            selected_log_prob = selected_element_log_prob.sum(dim=(-2, -1))
        x_t = x_next

    if not torch.isfinite(x_t).all() or not torch.isfinite(selected_log_prob).all():
        raise FloatingPointError("Flow policy sampling produced non-finite values.")
    index_tensor = None
    if selected_index is not None:
        index_tensor = torch.full(
            (batch_size,),
            selected_index,
            device=condition_states.device,
            dtype=torch.long,
        )
    return FlowPolicySample(
        actions=x_t.float(),
        old_log_probs=selected_log_prob.float(),
        flow_x_t=selected_x_t,
        flow_x_next=selected_x_next,
        denoise_index=index_tensor,
        old_per_token_log_probs=flow_token_log_probs(selected_element_log_prob).float(),
        transition_mean=selected_mean,
        transition_std=selected_std,
        second_x_t=second_x_t,
        second_x_next=second_x_next,
        second_denoise_index=None if second_index is None else torch.full(
            (batch_size,), second_index, device=condition_states.device, dtype=torch.long,
        ),
        second_per_token_log_probs=second_log_probs,
        second_transition_mean=second_mean,
        second_transition_std=second_std,
    )
