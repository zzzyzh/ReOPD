import math
from dataclasses import asdict, dataclass
from typing import Any

from verl.utils.vla_utils.flow_sampling import build_action_position_ids, integrate_flow

import torch
import torch.nn as nn
import torch.nn.functional as F


# Flow-matching time distribution shared with the SFT checkpoints.
FLOW_TIME_BETA_ALPHA = 1.5
FLOW_TIME_BETA_BETA = 1.0
FLOW_TIME_SCALE = 0.999
FLOW_TIME_OFFSET = 0.001

FLOW_SUFFIX_ATTENTION = "full"
FLOW_ATTENTION_BACKEND = "sdpa"


@dataclass(frozen=True)
class FlowConfig:
    """One timestep token followed by action tokens using Qwen mRoPE."""
    hidden_size: int
    action_dim: int
    horizon: int
    time_embedding_dim: int = 256
    time_max_period: float = 10000.0
    initializer_range: float = 0.02
    action_activation: str = "gelu_tanh"
    time_activation: str = "silu"
    suffix_attention: str = FLOW_SUFFIX_ATTENTION
    attention_backend: str = FLOW_ATTENTION_BACKEND

    def __post_init__(self) -> None:
        for name in ("hidden_size", "action_dim", "horizon", "time_embedding_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.time_embedding_dim % 2:
            raise ValueError("time_embedding_dim must be even.")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive.")
        if self.action_activation != "gelu_tanh" or self.time_activation != "silu":
            raise ValueError("flow requires GELU-tanh action MLPs and a SiLU time MLP.")
        if self.suffix_attention != FLOW_SUFFIX_ATTENTION:
            raise ValueError("flow action attention must be full.")
        if self.attention_backend != FLOW_ATTENTION_BACKEND:
            raise ValueError("flow requires SDPA attention.")
        if self.time_max_period <= 0:
            raise ValueError("last0 timestep encoding requires a positive max_period (default 10000).")

    @property
    def suffix_length(self) -> int:
        return self.horizon + 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> "FlowConfig":
        return cls(**saved)


def resolve_flow_config(
    saved_config: dict[str, Any] | None,
    *,
    hidden_size: int,
    action_dim: int,
    horizon: int,
    time_embedding_dim: int | None = None,
    time_max_period: float | None = None,
    initializer_range: float = 0.02,
) -> FlowConfig:
    """Restore the timestep-token layout without overriding saved dimensions."""
    overrides = {
        name: value for name, value in {
            "time_embedding_dim": time_embedding_dim,
            "time_max_period": time_max_period,
        }.items() if value is not None
    }
    if saved_config is None:
        return FlowConfig(
            hidden_size=hidden_size, action_dim=action_dim, horizon=horizon,
            initializer_range=initializer_range, **overrides,
        )
    config = FlowConfig.from_dict(saved_config)
    for name, value in dict(hidden_size=hidden_size, action_dim=action_dim, horizon=horizon, **overrides).items():
        if getattr(config, name) != value:
            raise ValueError(
                f"flow {name}={value!r} conflicts with checkpoint value {getattr(config, name)!r}."
            )
    return config


@dataclass
class FlowMatchingLossOutput:
    loss: torch.Tensor
    per_element_loss: torch.Tensor
    prediction: torch.Tensor
    target: torch.Tensor
    noisy_actions: torch.Tensor
    timestep: torch.Tensor
    prediction_norm: torch.Tensor
    target_norm: torch.Tensor


def sample_flow_time(batch_size, device):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    alpha = torch.as_tensor(FLOW_TIME_BETA_ALPHA, dtype=torch.float32, device=device)
    beta = torch.as_tensor(FLOW_TIME_BETA_BETA, dtype=torch.float32, device=device)
    return torch.distributions.Beta(alpha, beta).sample((batch_size,)) * FLOW_TIME_SCALE + FLOW_TIME_OFFSET


def sample_flow_noise(actions):
    return torch.randn(actions.shape, device=actions.device, dtype=torch.float32)


def create_last0_time_embedding(
    timestep: torch.Tensor, dimension: int, max_period: float = 10000.0,
) -> torch.Tensor:
    """LaST0/DiT Fourier encoding: cos then sin, with frequencies exp(-log(M)*i/half)."""
    if timestep.ndim != 1 or dimension <= 0 or dimension % 2:
        raise ValueError("Expected timestep [B] and a positive even embedding dimension.")
    if max_period <= 0:
        raise ValueError("max_period must be positive.")
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timestep.device) / half
    )
    phases = timestep.float()[:, None] * frequencies[None, :]
    return torch.cat((torch.cos(phases), torch.sin(phases)), dim=-1)


class FlowAdapter(nn.Module):
    """Continuous action/time adapters around a Qwen action-token suffix."""

    def __init__(self, config: FlowConfig):
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size

        self.action_in_fc1 = nn.Linear(config.action_dim, hidden_size, bias=True)
        self.action_in_fc2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.time_fc1 = nn.Linear(config.time_embedding_dim, hidden_size, bias=True)
        self.time_fc2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.action_out_fc1 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.action_out_fc2 = nn.Linear(hidden_size, config.action_dim, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (
            self.action_in_fc1,
            self.action_in_fc2,
            self.time_fc1,
            self.time_fc2,
            self.action_out_fc1,
        ):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.action_out_fc2.weight)
        nn.init.zeros_(self.action_out_fc2.bias)

    @property
    def parameter_dtype(self) -> torch.dtype:
        return self.action_in_fc1.weight.dtype

    @property
    def parameter_device(self) -> torch.device:
        return self.action_in_fc1.weight.device

    def embed_action_tokens(self, noisy_actions: torch.Tensor) -> torch.Tensor:
        """LaST0 action encoder: Linear -> GELU(tanh) -> Linear, without position/time addition."""
        if noisy_actions.ndim != 3 or noisy_actions.shape[1:] != (self.config.horizon, self.config.action_dim):
            raise ValueError(
                f"Expected actions [B, {self.config.horizon}, {self.config.action_dim}], "
                f"got {tuple(noisy_actions.shape)}."
            )
        if not torch.isfinite(noisy_actions).all():
            raise ValueError("noisy_actions must contain only finite values.")
        actions = noisy_actions.to(device=self.parameter_device, dtype=self.parameter_dtype)
        return self.action_in_fc2(F.gelu(self.action_in_fc1(actions), approximate="tanh"))

    def embed_time_token(self, timestep: torch.Tensor) -> torch.Tensor:
        """Return one timestep token per sample, recomputed at every denoising step."""
        if timestep.ndim != 1 or not torch.isfinite(timestep).all():
            raise ValueError("timestep must be finite and have shape [B].")
        timestep = timestep.to(device=self.parameter_device, dtype=torch.float32)
        embedding = create_last0_time_embedding(
            timestep, self.config.time_embedding_dim, self.config.time_max_period
        )
        time_hidden = self.time_fc2(F.silu(self.time_fc1(embedding.to(self.parameter_dtype))))
        return time_hidden[:, None, :]

    def embed_suffix_tokens(self, noisy_actions: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Place exactly one timestep token before the action embeddings."""
        if noisy_actions.shape[0] != timestep.shape[0]:
            raise ValueError("Actions and timestep must have the same batch size.")
        action_hidden = self.embed_action_tokens(noisy_actions)
        time_token = self.embed_time_token(timestep)
        return torch.cat((time_token, action_hidden), dim=1)

    def decode_velocity(self, action_hidden: torch.Tensor) -> torch.Tensor:
        expected_shape = (
            action_hidden.shape[0],
            self.config.horizon,
            self.config.hidden_size,
        ) if action_hidden.ndim == 3 else None
        if action_hidden.ndim != 3 or tuple(action_hidden.shape) != expected_shape:
            raise ValueError(
                "action_hidden must have shape "
                f"[B, {self.config.horizon}, {self.config.hidden_size}], got "
                f"{tuple(action_hidden.shape)}."
            )
        hidden = action_hidden.to(
            device=self.parameter_device,
            dtype=self.action_out_fc1.weight.dtype,
        )
        hidden = F.gelu(self.action_out_fc1(hidden), approximate="tanh")
        return self.action_out_fc2(hidden).float()


def get_qwen_text_attention_backend(qwen_backbone: nn.Module) -> str | None:
    language_model = getattr(qwen_backbone, "language_model", None)
    config = getattr(language_model, "config", None)
    if config is None:
        config = getattr(qwen_backbone, "config", None)
        config = getattr(config, "text_config", config)
    return getattr(config, "_attn_implementation", None)


def validate_flow_backbone(qwen_backbone: nn.Module, *, require_cache: bool = True) -> None:
    """Require SDPA and allow checkpointing when replay does not retain a KV cache."""
    language_model = getattr(qwen_backbone, "language_model", None)
    if language_model is None:
        raise TypeError("flow requires a Qwen3-VL backbone with a language_model module.")
    backend = get_qwen_text_attention_backend(qwen_backbone)
    if backend != FLOW_ATTENTION_BACKEND:
        raise ValueError(
            "flow requires Qwen SDPA attention for its custom full-action 4D mask; "
            f"got attention backend {backend!r}."
        )
    if require_cache and language_model.training and bool(getattr(language_model, "gradient_checkpointing", False)):
        raise ValueError(
            "flow requires a differentiable KV cache and is incompatible with "
            "gradient checkpointing. Disable gradient checkpointing."
        )


def build_full_action_attention_mask(
    prefix_mask: torch.Tensor,
    horizon: int,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Action queries see prefix, time and all actions; the time query sees prefix and itself."""
    if prefix_mask.ndim != 2:
        raise ValueError(
            f"prefix_mask must have shape [B, P], got {tuple(prefix_mask.shape)}."
        )
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    if not dtype.is_floating_point:
        raise TypeError(f"attention mask dtype must be floating point, got {dtype}.")

    prefix_valid = prefix_mask.bool()
    if not prefix_valid.any(dim=1).all():
        raise ValueError("Every sample must contain at least one valid prefix token.")

    suffix_length = horizon + 1
    batch_size, prefix_length = prefix_valid.shape
    mask_value = torch.finfo(dtype).min
    prefix_additive = torch.where(
        prefix_valid[:, None, None, :],
        torch.zeros((), dtype=dtype, device=prefix_mask.device),
        torch.full((), mask_value, dtype=dtype, device=prefix_mask.device),
    ).expand(batch_size, 1, suffix_length, prefix_length)
    action_additive = torch.zeros(
        batch_size,
        1,
        suffix_length,
        suffix_length,
        dtype=dtype,
        device=prefix_mask.device,
    )
    action_additive[:, :, :1, 1:] = mask_value
    return torch.cat([prefix_additive, action_additive], dim=-1)


def build_joint_action_attention_mask(
    prefix_mask: torch.Tensor,
    suffix_length: int,
    *,
    prefix_query_length: int,
) -> torch.Tensor:
    """Causal prefix/time queries and bidirectional actions, including cached prefix keys."""
    if prefix_mask.ndim != 2 or not 0 < prefix_query_length <= prefix_mask.shape[1]:
        raise ValueError("Expected a 2D prefix mask containing the current prefix queries.")
    if suffix_length <= 1:
        raise ValueError("Expected exactly one timestep token followed by action tokens.")
    prefix_length = prefix_mask.shape[1]
    cached_length = prefix_length - prefix_query_length
    device = prefix_mask.device
    query_positions = torch.arange(cached_length, prefix_length + suffix_length, device=device)
    key_positions = torch.arange(prefix_length + suffix_length, device=device)
    allowed = key_positions[None, :] <= query_positions[:, None]
    action_start = prefix_length + 1
    allowed = allowed | (
        (query_positions[:, None] >= action_start)
        & (key_positions[None, :] >= action_start)
    )
    key_valid = torch.cat([
        prefix_mask.bool(),
        torch.ones(prefix_mask.shape[0], suffix_length, dtype=torch.bool, device=device),
    ], dim=-1)
    return allowed[None, None, :, :] & key_valid[:, None, None, :]


def _cache_length(past_key_values: Any) -> int:
    if past_key_values is None or not hasattr(past_key_values, "get_seq_length"):
        raise TypeError("flow requires a DynamicCache-compatible past_key_values object.")
    return int(past_key_values.get_seq_length())


def _crop_cache(past_key_values: Any, prefix_length: int) -> None:
    crop = getattr(past_key_values, "crop", None)
    if not callable(crop):
        raise TypeError("flow requires past_key_values.crop() for suffix cache cleanup.")
    crop(prefix_length)
    actual_length = _cache_length(past_key_values)
    if actual_length != prefix_length:
        raise RuntimeError(
            "flow failed to restore the prefix-only cache: "
            f"expected {prefix_length}, got {actual_length}."
        )


def predict_flow_velocity(
    qwen_backbone: nn.Module,
    flow_adapter: FlowAdapter,
    past_key_values: Any,
    prefix_mask: torch.Tensor,
    rope_deltas: torch.Tensor,
    noisy_actions: torch.Tensor,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, Any]:
    """Append one denoising suffix; callers restore the reusable prefix cache."""
    validate_flow_backbone(qwen_backbone)
    prefix_length = _cache_length(past_key_values)
    if prefix_mask.ndim != 2 or prefix_mask.shape[1] != prefix_length:
        raise ValueError(
            "prefix_mask width must match the physical KV cache length; got "
            f"mask={tuple(prefix_mask.shape)}, cache_length={prefix_length}."
        )
    if noisy_actions.shape[0] != prefix_mask.shape[0]:
        raise ValueError(
            f"Action batch size {noisy_actions.shape[0]} does not match prefix batch size "
            f"{prefix_mask.shape[0]}."
        )

    action_tokens = flow_adapter.embed_suffix_tokens(noisy_actions, timestep)
    action_tokens = action_tokens.to(device=prefix_mask.device)
    horizon = flow_adapter.config.horizon
    suffix_length = flow_adapter.config.suffix_length
    attention_mask = build_full_action_attention_mask(
        prefix_mask,
        horizon,
        dtype=action_tokens.dtype,
    )
    cache_position = torch.arange(
        prefix_length,
        prefix_length + suffix_length,
        device=action_tokens.device,
        dtype=torch.long,
    )
    position_ids = build_action_position_ids(
        prefix_length=prefix_length,
        horizon=suffix_length,
        batch_size=action_tokens.shape[0],
        rope_deltas=rope_deltas,
        device=action_tokens.device,
    )

    outputs = qwen_backbone(
        inputs_embeds=action_tokens,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        use_cache=True,
        return_dict=True,
    )
    output_cache = outputs.past_key_values
    expected_cache_length = prefix_length + suffix_length
    actual_cache_length = _cache_length(output_cache)
    if actual_cache_length != expected_cache_length:
        raise RuntimeError(
            "Qwen action suffix produced an unexpected cache length: "
            f"expected {expected_cache_length}, got {actual_cache_length}."
        )
    if outputs.last_hidden_state.shape != action_tokens.shape:
        raise RuntimeError(
            "Qwen action suffix hidden shape mismatch: expected "
            f"{tuple(action_tokens.shape)}, got {tuple(outputs.last_hidden_state.shape)}."
        )
    velocity = flow_adapter.decode_velocity(outputs.last_hidden_state[:, -horizon:, :])
    return velocity, output_cache


def prepare_flow_training_inputs(
    flow_adapter: FlowAdapter,
    actions: torch.Tensor,
    *,
    noise: torch.Tensor | None = None,
    timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample the flow path once, before either a joint or cached forward."""
    config = flow_adapter.config
    if actions.ndim != 3 or actions.shape[1:] != (config.horizon, config.action_dim):
        raise ValueError(
            f"actions must have shape [B, {config.horizon}, {config.action_dim}], "
            f"got {tuple(actions.shape)}."
        )
    actions = actions.to(device=flow_adapter.parameter_device, dtype=torch.float32)
    if noise is None:
        noise = sample_flow_noise(actions)
    elif noise.shape != actions.shape:
        raise ValueError(f"noise must have shape {tuple(actions.shape)}, got {tuple(noise.shape)}.")
    else:
        noise = noise.to(device=actions.device, dtype=torch.float32)
    if timestep is None:
        timestep = sample_flow_time(actions.shape[0], actions.device)
    elif timestep.shape != (actions.shape[0],):
        raise ValueError(f"timestep must have shape [{actions.shape[0]}], got {tuple(timestep.shape)}.")
    else:
        timestep = timestep.to(device=actions.device, dtype=torch.float32)
    if not torch.isfinite(actions).all() or not torch.isfinite(noise).all():
        raise ValueError("Actions and noise must contain only finite values.")
    if (
        not torch.isfinite(timestep).all()
        or (timestep < FLOW_TIME_OFFSET).any()
        or (timestep > FLOW_TIME_OFFSET + FLOW_TIME_SCALE).any()
    ):
        raise ValueError(
            f"timestep must be finite and lie in [{FLOW_TIME_OFFSET}, "
            f"{FLOW_TIME_OFFSET + FLOW_TIME_SCALE}]."
        )
    time = timestep[:, None, None]
    return time * noise + (1.0 - time) * actions, noise - actions, timestep


def flow_loss_from_prediction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    noisy_actions: torch.Tensor,
    timestep: torch.Tensor,
) -> FlowMatchingLossOutput:
    """Package the same SFT objective for joint and cached velocity forwards."""
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"flow returned shape {tuple(prediction.shape)}, expected {tuple(target.shape)}."
        )
    prediction = prediction.float()
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("flow produced non-finite velocity predictions.")
    per_element_loss = F.mse_loss(target, prediction, reduction="none")
    return FlowMatchingLossOutput(
        loss=per_element_loss.mean(),
        per_element_loss=per_element_loss,
        prediction=prediction,
        target=target,
        noisy_actions=noisy_actions,
        timestep=timestep,
        prediction_norm=prediction.norm(dim=-1).mean(),
        target_norm=target.norm(dim=-1).mean(),
    )


def compute_flow_loss(
    qwen_backbone: nn.Module,
    flow_adapter: FlowAdapter,
    past_key_values: Any,
    prefix_mask: torch.Tensor,
    rope_deltas: torch.Tensor,
    actions: torch.Tensor,
    *,
    noise: torch.Tensor | None = None,
    timestep: torch.Tensor | None = None,
) -> FlowMatchingLossOutput:
    """Compute the same objective for callers that already have a prefix cache."""
    prefix_length = _cache_length(past_key_values)
    if not callable(getattr(past_key_values, "crop", None)):
        raise TypeError("flow requires past_key_values.crop() for suffix cache cleanup.")
    noisy_actions, target, timestep = prepare_flow_training_inputs(
        flow_adapter, actions, noise=noise, timestep=timestep,
    )
    output_cache = None
    try:
        prediction, output_cache = predict_flow_velocity(
            qwen_backbone, flow_adapter, past_key_values, prefix_mask,
            rope_deltas, noisy_actions, timestep,
        )
    finally:
        _crop_cache(output_cache if output_cache is not None else past_key_values, prefix_length)
    return flow_loss_from_prediction(prediction, target, noisy_actions, timestep)


@torch.no_grad()
def sample_flow_actions(
    qwen_backbone: nn.Module,
    flow_adapter: FlowAdapter,
    past_key_values: Any,
    prefix_mask: torch.Tensor,
    rope_deltas: torch.Tensor,
    *,
    num_steps: int = 5,
    noise: torch.Tensor | None = None,
    sampling_method: str = "flow_ode",
    sde_noise_level: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    prefix_length = _cache_length(past_key_values)
    if prefix_mask.ndim != 2 or prefix_mask.shape[1] != prefix_length:
        raise ValueError("prefix_mask width must match the physical KV cache length.")
    if not callable(getattr(past_key_values, "crop", None)):
        raise TypeError("flow requires past_key_values.crop().")
    cache = past_key_values

    def velocity(actions, timestep):
        nonlocal cache
        output_cache = None
        try:
            prediction, output_cache = predict_flow_velocity(
                qwen_backbone, flow_adapter, cache, prefix_mask,
                rope_deltas, actions, timestep,
            )
        finally:
            cache = output_cache if output_cache is not None else cache
            _crop_cache(cache, prefix_length)
        return prediction

    return integrate_flow(
        velocity,
        (prefix_mask.shape[0], flow_adapter.config.horizon, flow_adapter.config.action_dim),
        prefix_mask.device, num_steps=num_steps, noise=noise, sampling_method=sampling_method,
        sde_noise_level=sde_noise_level, generator=generator,
    )
