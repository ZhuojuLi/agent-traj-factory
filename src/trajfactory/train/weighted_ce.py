"""Numerically stable PyTorch per-token weighted cross-entropy loss."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

ReductionMode = Literal["weight_mean", "supervised_mean", "sum"]


def renormalize_token_weights(
    token_weights: torch.Tensor,
    targets: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Renormalize positive weights so sum(w) equals count of active supervised tokens."""
    w = token_weights.float()
    if targets is not None:
        active = (targets != ignore_index) & (w > 0.0)
    else:
        active = w > 0.0
    clean_w = torch.where(active, w, torch.zeros_like(w))
    active_count = active.sum().to(clean_w.dtype)
    w_sum = clean_w.sum()
    scale = torch.where(w_sum > 0.0, active_count / torch.clamp(w_sum, min=1e-12), 0.0)
    return clean_w * scale


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    ignore_index: int = -100,
    reduction: ReductionMode = "weight_mean",
) -> torch.Tensor:
    """Compute per-token weighted cross-entropy safely on all-zero masks and extreme logits.

    Guarantees:
    1. All-zero masks or all-ignored targets return a finite ``0.0`` scalar attached to the
       autograd graph whose backward pass produces exact zero gradients (0 NaNs, 0 Infs).
    2. Extreme logits (e.g. ``[-1e4, +1e4]``) are evaluated via FP32 log-sum-exp without
       overflow/underflow or ``0.0 * inf`` NaN contamination at masked positions.
    3. Renormalization gradient equivalence: ``reduction="supervised_mean"`` on token-count
       renormalized weights yields the exact same loss and gradients as ``reduction="weight_mean"``
       on unnormalized weights (and ``weight_mean`` is invariant to any positive scalar scaling).
    """
    if logits.ndim not in (2, 3):
        raise ValueError(f"logits must have shape (N, V) or (B, T, V), got {tuple(logits.shape)}")
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size).float()
    flat_targets = targets.reshape(-1).long()
    flat_weights = token_weights.reshape(-1).float()

    if (
        flat_logits.shape[0] != flat_targets.shape[0]
        or flat_logits.shape[0] != flat_weights.shape[0]
    ):
        raise ValueError(
            f"Batch/token count mismatch: logits={flat_logits.shape[0]}, "
            f"targets={flat_targets.shape[0]}, weights={flat_weights.shape[0]}"
        )
    if torch.any(flat_weights < 0.0):
        raise ValueError("token_weights must be non-negative")

    in_vocab = (flat_targets >= 0) & (flat_targets < vocab_size)
    valid_mask = (flat_targets != ignore_index) & in_vocab & (flat_weights > 0.0)

    # Replace masked targets with 0 before gather and detach masked positions via torch.where.
    safe_targets = torch.where(valid_mask, flat_targets, torch.zeros_like(flat_targets))
    per_tok_nll = F.cross_entropy(flat_logits, safe_targets, reduction="none")
    masked_nll = torch.where(valid_mask, per_tok_nll, torch.zeros_like(per_tok_nll))
    eff_weights = torch.where(valid_mask, flat_weights, torch.zeros_like(flat_weights))

    weighted_sum = (masked_nll * eff_weights).sum()
    zero_anchor = (flat_logits * 0.0).sum()

    if reduction == "sum":
        return torch.where(valid_mask.any(), weighted_sum, zero_anchor)
    if reduction == "supervised_mean":
        sup_count = valid_mask.sum().to(flat_logits.dtype)
        safe_denom = torch.clamp(sup_count, min=1.0)
        return torch.where(sup_count > 0.0, weighted_sum / safe_denom, zero_anchor)
    if reduction == "weight_mean":
        w_sum = eff_weights.sum()
        safe_denom = torch.clamp(w_sum, min=1e-12)
        return torch.where(w_sum > 0.0, weighted_sum / safe_denom, zero_anchor)

    raise ValueError(f"Unsupported reduction mode: {reduction!r}")
