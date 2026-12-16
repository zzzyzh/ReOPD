"""Advantage fusion and RL/OPD weights for ReOPD.

FusionWeightStrategy sets the per-update weights (w_rl, w_opd) with
w_rl + w_opd = 1, build_fused_advantages combines the frozen env and teacher
credit with them, and compute_fused_policy_loss is the PPO loss on the result.
"""

from dataclasses import asdict, dataclass
import math

import torch

import verl.utils.torch_functional as verl_F


@dataclass(frozen=True)
class FusionWeightStrategy:
    """Per-update (w_rl, w_opd) with w_rl + w_opd = 1, a pure function of the step.

    w_opd moves from opd_start to opd_end over total_steps outer updates along
    s(q) = (tanh(k(q - 1/2)) - tanh(-k/2)) / (tanh(k/2) - tanh(-k/2)), where
    q = 3p / (1 + 2p) rescales p = t/(T-1) so that s = 1/2 at p = 1/4. With the
    default symmetric opd_start/opd_end the weights cross there: the teacher leads
    for the first quarter of the horizon and the environment after that.
    w_opd scales the teacher credit and w_rl the env advantage of the executed bins.
    """

    total_steps: int
    opd_start: float = 0.9
    opd_end: float = 0.1
    tanh_steepness: float = 6.0

    def __post_init__(self):
        if isinstance(self.total_steps, bool) or not isinstance(self.total_steps, int) or self.total_steps < 2:
            raise ValueError("strategy total_steps must be an integer of at least 2")
        for field in ("opd_start", "opd_end", "tanh_steepness"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"strategy {field} must be a number")
            object.__setattr__(self, field, float(value))
        for field in ("opd_start", "opd_end"):
            value = getattr(self, field)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"strategy {field} must be finite and in [0, 1]")
        if self.opd_end > self.opd_start:
            raise ValueError("strategy opd_end must not exceed opd_start; the OPD weight decreases")
        if not math.isfinite(self.tanh_steepness) or self.tanh_steepness <= 0:
            raise ValueError("strategy tanh_steepness must be finite and positive")

    @classmethod
    def from_config(cls, reopd, total_epochs):
        settings = dict(reopd.get("strategy", None) or {})
        total_steps = settings.pop("total_steps", None)
        return cls(total_steps=total_epochs if total_steps is None else total_steps, **settings)

    def progress(self, step):
        """s in [0, 1] with s(0) = 0 and s(T - 1) = 1."""

        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        p = min(step / (self.total_steps - 1), 1.0)
        q = 3 * p / (1.0 + 2 * p)
        k = self.tanh_steepness
        low, high = math.tanh(-k * 0.5), math.tanh(k * 0.5)
        return (math.tanh(k * (q - 0.5)) - low) / (high - low)

    def weights(self, step):
        """(w_rl, w_opd) for outer update `step`."""

        w_opd = self.opd_start + (self.opd_end - self.opd_start) * self.progress(step)
        return 1.0 - w_opd, w_opd

    def state_dict(self):
        """JSON-safe configuration for checkpoint sidecars; there is no runtime state."""
        return asdict(self)


def _masked_mean(values, mask):
    mask = mask.bool()
    return values[mask].double().mean().item() if mask.any() else None


def _decision_auc(score, label):
    """Rank AUC of score for a binary label (ties get average ranks); None if one class."""

    score, label = score.double(), label.bool()
    positives, negatives = int(label.sum()), int((~label).sum())
    if not positives or not negatives:
        return None
    _, inverse, counts = torch.unique(score, return_inverse=True, return_counts=True)
    first = torch.cumsum(counts, 0) - counts + 1
    ranks = (first + (counts - 1) / 2.0).double()[inverse]
    return ((ranks[label].sum() - positives * (positives + 1) / 2.0) / (positives * negatives)).item()


def value_diagnostics(teacher_values, student_values, returns, success, step_mask):
    """critic/values/* logs: V_T and V_S per outcome, AUC for trajectory success, EV.

    All inputs are [B, T] except success [B]. AUCs are per valid decision against
    the success of its trajectory; explained variance is against the env returns.
    Undefined entries (one outcome class only) are omitted rather than logged as NaN.
    """

    valid = step_mask.bool()
    succ = valid & success.bool().unsqueeze(-1)
    fail = valid & ~success.bool().unsqueeze(-1)
    label = success.bool().unsqueeze(-1).expand_as(valid)[valid]
    target = returns.double()[valid]
    metrics = {}
    for name, values in (("teacher", teacher_values), ("student", student_values)):
        values = values.double()
        entries = {
            f"critic/values/{name}_mean": _masked_mean(values, valid),
            f"critic/values/{name}_mean_succ": _masked_mean(values, succ),
            f"critic/values/{name}_mean_fail": _masked_mean(values, fail),
            f"critic/values/{name}_auc": _decision_auc(values[valid], label),
        }
        if target.numel() > 1 and target.var() > 0:
            entries[f"critic/values/{name}_ev"] = (1.0 - (target - values[valid]).var() / target.var()).item()
        metrics.update({key: value for key, value in entries.items() if value is not None})
    return metrics


def masked_rms(values, step_mask):
    """sqrt(mean(x^2)) over the valid decisions of a [B, T] or [B, T, A] tensor; 0 if none."""

    mask = step_mask.bool().to(values.device)
    while mask.dim() < values.dim():
        mask = mask.unsqueeze(-1)
    selected = values.double()[mask.expand_as(values)]
    return selected.square().mean().sqrt().item() if selected.numel() else 0.0


def build_fused_advantages(env_advantages, teacher_gap, step_mask, *, w_rl, w_opd):
    """Fuse frozen env and executed-bin teacher credit per coordinate.

    env_advantages [B, T] is the whitened GAE of each executed chunk; teacher_gap
    [B, T, A] is the teacher credit of its executed bins. With e = w_rl * A
    broadcast to every coordinate and t_j = w_opd * g_j, the term with the larger
    weight leads (t_j while w_opd > w_rl, e after the weights cross, ties included)
    and the follower f keeps only the part that agrees with the sign of the leader l:
    f' = sign(l) * max(sign(l) * f, 0). The fused advantage is the sum of the leader
    and the filtered follower. Returns and value targets stay environment-only.
    """

    if env_advantages.shape != step_mask.shape or teacher_gap.shape[:-1] != step_mask.shape:
        raise ValueError(
            "Expected [B, T] env advantages and mask with a [B, T, A] teacher gap, got "
            f"{tuple(env_advantages.shape)}, {tuple(step_mask.shape)} and "
            f"{tuple(teacher_gap.shape)}."
        )
    w_rl, w_opd = float(w_rl), float(w_opd)
    for name, value in (("w_rl", w_rl), ("w_opd", w_opd)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    with torch.no_grad():
        dtype = torch.promote_types(env_advantages.dtype, torch.float32)
        decision = step_mask.bool()
        # Padding steps may hold non-finite teacher scores; they never reach the loss.
        gap = torch.where(
            decision.unsqueeze(-1),
            teacher_gap.to(dtype),
            torch.zeros_like(teacher_gap, dtype=dtype),
        )
        if not torch.isfinite(gap).all():
            raise FloatingPointError("Non-finite teacher gap on a valid decision.")
        teacher = w_opd * gap
        entries = decision.unsqueeze(-1).expand_as(teacher)
        env = (w_rl * env_advantages.to(dtype)).unsqueeze(-1).expand_as(teacher)
        raw_env, raw_teacher = env, teacher
        if w_opd > w_rl:
            env = _keep_agreeing_part(teacher, env)
        else:
            teacher = _keep_agreeing_part(env, teacher)
        fused = (env + teacher) * entries
        metrics = _fusion_metrics(raw_env, raw_teacher, env, teacher, fused, entries)
        metrics["actor/rl_weight"] = w_rl
        metrics["actor/opd_weight"] = w_opd
    return fused, metrics


def _keep_agreeing_part(leader, follower):
    """Part of the weighted follower along the sign of the weighted leader (same shape)."""

    sign = torch.sign(leader)
    return sign * (sign * follower).clamp(min=0.0)


def _fusion_metrics(raw_env, raw_teacher, env, teacher, fused, entries):
    """Masked diagnostics over valid entries; every term is already weighted.

    Magnitudes use the filtered terms e' and t'. critic/advantages/frac/* compare signs:
      conflict                 share of entries where e and t have opposite signs;
      filtered_{env,teacher}   share of entries the filter changed in e or t;
      <stage>_flip_<ref>_<dir> share of entries with ref > 0 (pos) or ref < 0 (neg)
                               whose sum has the opposite sign, where ref is the
                               unfiltered e or t and the sum is e + t before filtering
                               (raw) or the fused advantage e' + t' (fused).
    raw_flip_env_pos is the teacher veto of positive env credit; raw_flip_teacher_*
    is the env overriding the teacher.
    """

    mask = entries.to(env.dtype)
    count = mask.sum().clamp(min=1.0)

    def mean(values):
        return ((values.to(env.dtype) * mask).sum() / count).item()

    def rate(event, given):
        given = given & entries
        return ((event & given).sum() / given.sum().clamp(min=1)).item()

    env_abs = mean(env.abs())
    teacher_abs = mean(teacher.abs())
    metrics = {
        "critic/advantages/env_abs_mean": env_abs,
        "critic/advantages/teacher_mean": mean(teacher),
        "critic/advantages/teacher_abs_mean": teacher_abs,
        "critic/advantages/teacher_to_env_abs": teacher_abs / max(env_abs, 1e-8),
        "critic/advantages/fused_abs_mean": mean(fused.abs()),
        "critic/advantages/frac/conflict": mean(raw_env * raw_teacher < 0),
        "critic/advantages/frac/filtered_env": mean(env != raw_env),
        "critic/advantages/frac/filtered_teacher": mean(teacher != raw_teacher),
    }
    for stage, total in (("raw", raw_env + raw_teacher), ("fused", fused)):
        for name, ref in (("env", raw_env), ("teacher", raw_teacher)):
            metrics[f"critic/advantages/frac/{stage}_flip_{name}_pos"] = rate(total < 0, ref > 0)
            metrics[f"critic/advantages/frac/{stage}_flip_{name}_neg"] = rate(total > 0, ref < 0)
    return metrics


def compute_fused_policy_loss(
    old_log_prob, log_prob, advantages, step_mask, *, clip_ratio_high, clip_ratio_low,
    chunk_action_dim, average_actions,
):
    """PPO surrogate of fused [B, T, A] advantages on the executed action bins.

    old_log_prob and log_prob are executed-bin log-probs [B, T, A] with A = C * D:
    C actions of chunk_action_dim = D entries each (OFT: D tokens; Flow: D = 1,
    one entry per SDE action). The ratio and clip unit is one action. Entry losses
    are summed within actions, then averaged over actions if average_actions (OFT)
    or summed over them (Flow), and averaged over valid decisions.
    """

    dtype = torch.promote_types(log_prob.dtype, torch.float32)
    old_log_prob = old_log_prob.to(dtype)
    log_prob = log_prob.to(dtype)
    log_ratio = log_prob - old_log_prob
    if (
        isinstance(chunk_action_dim, bool) or not isinstance(chunk_action_dim, int)
        or chunk_action_dim <= 0 or log_ratio.shape[-1] % chunk_action_dim
    ):
        raise ValueError("chunk_action_dim must be a positive integer dividing the action-token dimension.")
    num_actions = log_ratio.shape[-1] // chunk_action_dim
    shape = (*log_ratio.shape[:-1], num_actions, chunk_action_dim)
    action_log_ratio = log_prob.reshape(shape).sum(dim=-1) - old_log_prob.reshape(shape).sum(dim=-1)
    joint_log_ratio = action_log_ratio.unsqueeze(-1).expand(shape).reshape_as(log_ratio)
    chunk_log_ratio = action_log_ratio.mean(dim=-1)
    advantages = advantages.detach().to(dtype)
    if advantages.shape != log_ratio.shape:
        raise ValueError(
            f"Fused advantages {tuple(advantages.shape)} must match the executed-bin "
            f"log-probs {tuple(log_ratio.shape)}."
        )
    ratio = torch.exp(
        joint_log_ratio.detach() + log_ratio - log_ratio.detach()
    )
    losses = -advantages * ratio
    clipped = -advantages * torch.clamp(
        ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high
    )
    per_entry = torch.maximum(losses, clipped).sum(dim=-1)
    if average_actions:
        per_entry = per_entry / num_actions
    entries = step_mask.unsqueeze(-1).expand_as(log_ratio)
    pg_loss = verl_F.masked_mean(per_entry, step_mask)

    with torch.no_grad():
        entries = entries.to(dtype)
        is_clipped = torch.gt(clipped, losses).to(dtype)
        positive = entries * (advantages > 0)
        negative = entries * (advantages < 0)
        info = {
            "clipfrac": verl_F.masked_mean(is_clipped, entries),
            "pos_clipfrac": (is_clipped * positive).sum() / positive.sum().clamp(min=1.0),
            "neg_clipfrac": (is_clipped * negative).sum() / negative.sum().clamp(min=1.0),
            "ppo_kl": verl_F.masked_mean(-chunk_log_ratio, step_mask),
        }
    return pg_loss, info
