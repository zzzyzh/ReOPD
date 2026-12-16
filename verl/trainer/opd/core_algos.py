"""Token objectives owned by OPD."""

from collections import defaultdict

import torch

import verl.utils.torch_functional as verl_F


OPD_MODES = (
    "token_sample",
    "token_topk",
)
OPD_REWARD_WEIGHT_MODES = ("student_p", "teacher_p", "none")

def resolve_opd_mode(top_k, action_mode="oft"):
    """Resolve the sampled or top-k objective of the token-level OPD credit."""

    if action_mode == "flow":
        if int(top_k) != 0:
            raise ValueError("Flow OPD has no categorical top-k; set opd.top_k=0.")
        return "token_sample"
    return "token_sample" if int(top_k) == 0 else "token_topk"


def compute_direct_advantage(token_level_rewards: torch.Tensor, step_mask: torch.Tensor):
    """Use the already-shaped OPD reward directly as advantage and return."""
    with torch.no_grad():
        mask = step_mask
        while mask.dim() < token_level_rewards.dim():
            mask = mask.unsqueeze(-1)
        advantages = token_level_rewards * mask
        returns = advantages.clone()
    return advantages, returns


def sampled_teacher_gap_metrics(student_log_probs, teacher_log_probs, step_mask):
    """Objective-independent teacher gap on the executed action bins.

    Inputs are [B, T, A] log-probs of the executed bins. k1 = log s - log t and
    k3 = t/s - 1 - log(t/s) estimate the per-coordinate KL(student || teacher)
    without bias only when the bins were sampled at the scored student temperature.
    """

    with torch.no_grad():
        student = student_log_probs.float()
        teacher = teacher_log_probs.to(student.device).float()
        mask = step_mask.to(student.device).float().unsqueeze(-1).expand_as(student)
        count = mask.sum().clamp(min=1.0)
        log_ratio = teacher - student
        k3 = torch.expm1(log_ratio.clamp(max=20.0)) - log_ratio
        return {
            "opd/kl_k1_per_token": ((-log_ratio * mask).sum() / count).item(),
            "opd/kl_k3_per_token": ((k3 * mask).sum() / count).item(),
        }


def denoise_step_masks(denoise_index, step_mask, num_steps):
    """Yield (k, mask, count) for each Flow denoise step k with valid decisions.

    denoise_index and step_mask share their [B, T] (or flattened) shape; mask keeps
    the valid decisions whose selected SDE step is k.
    """

    valid = step_mask.bool()
    index = denoise_index.to(valid.device).long()
    for k in range(int(num_steps)):
        mask = valid & (index == k)
        count = int(mask.sum().item())
        if count:
            yield k, mask, count


class DenoiseStepAverages:
    """Weighted averages of update diagnostics per Flow denoise step k.

    Each value is weighted by the size of the set it was averaged over (decisions,
    or the positive/negative entries of a clip fraction), so the result is the
    average over every update slice that held step k.
    """

    def __init__(self):
        self.totals = defaultdict(float)
        self.weights = defaultdict(float)

    def add(self, k, weight, **values):
        for name, value in values.items():
            self.totals[k, name] += float(value) * weight
            self.weights[k, name] += weight

    def metrics(self, prefix):
        return {
            f"{prefix}/k{k}/{name}": total / self.weights[k, name]
            for (k, name), total in sorted(self.totals.items())
            if self.weights[k, name] > 0
        }


def snapshot_logprob_abs_error(snapshot_log_probs, rollout_log_probs, step_mask):
    """Mean |snapshot - rollout| per coordinate of the valid decisions.

    The Flow snapshot replays the stored transition, and cached sampling and the fused
    replay can differ slightly in BF16 (MLP).
    """

    with torch.no_grad():
        drift = (snapshot_log_probs.float() - rollout_log_probs.to(snapshot_log_probs.device).float()).abs()
        mask = step_mask.to(drift.device).float().unsqueeze(-1).expand_as(drift)
        return ((drift * mask).sum() / mask.sum().clamp(min=1.0)).item()


def flow_teacher_gap_metrics(
    rm_scores, student_mean, teacher_mean, std, denoise_index, step_mask, num_steps
):
    """Split the Flow teacher gap into its KL and noise parts, overall and per step k.

    On the selected transition Y = mu_o + s * eps the raw gap of token j (its dims d) is
    g_j = log N(Y_j; mu_T, s^2) - log N(Y_j; mu_o, s^2) = -K_j + u_j, with the
    sample-free KL K_j = sum_d (mu_o - mu_T)^2 / (2 s^2) and the zero-mean
    u_j = -sum_d eps (mu_o - mu_T) / s; r_j = sqrt(2 K_j) is the distance in units of s.
    rm_scores is [B, T, J] with one entry per token (J = H when a token is a single-step
    action); the means and std are [B, T, H, D]. gap_pos_frac is the share of g_j > 0,
    Phi(-r_j / 2) in expectation. The teacher scale depends on k, so every quantity is
    also reported per denoise step.
    """

    with torch.no_grad():
        gap = rm_scores.float()
        batch_size, steps = gap.shape[:2]

        def per_token(tensor):
            return tensor.to(gap.device).float().reshape(batch_size, steps, gap.shape[-1], -1)

        std = per_token(std)
        kl = (per_token(student_mean) - per_token(teacher_mean)).square() / (2.0 * std.square())
        kl = kl.sum(dim=-1)
        noise = gap + kl
        distance = (2.0 * kl).sqrt()
        valid = step_mask.to(gap.device).bool()
        total = int(valid.sum().item())
        if total == 0:
            return {}

        def mean(values, mask):
            return values[mask].double().mean().item()

        metrics = {
            "opd/flow_kl_mean": mean(kl, valid),
            "opd/flow_u_abs_mean": mean(noise.abs(), valid),
            "opd/flow_r_mean": mean(distance, valid),
        }
        for k, mask, count in denoise_step_masks(denoise_index, valid, num_steps):
            metrics.update({
                f"opd/k{k}/decision_frac": count / total,
                f"opd/k{k}/rm_scores_mean": mean(gap, mask),
                f"opd/k{k}/rm_scores_abs_mean": mean(gap.abs(), mask),
                f"opd/k{k}/kl_mean": mean(kl, mask),
                f"opd/k{k}/u_abs_mean": mean(noise.abs(), mask),
                f"opd/k{k}/r_mean": mean(distance, mask),
                f"opd/k{k}/gap_pos_frac": mean((gap > 0).float(), mask),
            })
        return metrics


def compute_candidate_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    step_mask,
    clip_ratio_high,
    clip_ratio_low,
    candidate_mask=None,
):
    """Candidate-wise clipped OPD loss."""
    if advantages.dim() <= step_mask.dim():
        raise ValueError("Candidate OPD requires dimensions beyond [B, T].")
    if candidate_mask is None:
        candidate_mask = torch.ones_like(advantages, dtype=torch.bool)
    elif candidate_mask.shape != advantages.shape:
        raise ValueError("Candidate mask and advantages must have identical shapes.")
    candidate_mask = candidate_mask.bool()
    log_ratio = torch.clamp(log_prob.float() - old_log_prob.float(), -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    losses = -advantages.float() * ratio
    clipped = -advantages.float() * torch.clamp(
        ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high
    )
    tensor = torch.where(
        candidate_mask, torch.maximum(losses, clipped), torch.zeros_like(losses)
    )
    reduce_dims = tuple(range(step_mask.dim(), tensor.dim()))
    pg_loss = verl_F.masked_mean(tensor.sum(dim=reduce_dims), step_mask)
    masked_log_ratio = torch.where(
        candidate_mask, log_ratio, torch.zeros_like(log_ratio)
    )
    ppo_kl = verl_F.masked_mean((-masked_log_ratio).sum(dim=reduce_dims), step_mask)
    expanded_mask = step_mask
    while expanded_mask.dim() < losses.dim():
        expanded_mask = expanded_mask.unsqueeze(-1)
    loss_mask = candidate_mask & expanded_mask.bool()
    clipfrac = verl_F.masked_mean(
        torch.gt(clipped, losses).float(), loss_mask
    )
    return pg_loss, clipfrac, ppo_kl
