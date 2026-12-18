"""Correctness-gated discrete block weighting with exact shard token renormalization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from trajfactory.weight.block_nll import CalibratedBlock


@dataclass(slots=True)
class GatedWeightConfig:
    """Configuration for correctness-gated NLL block weighting."""

    tiers: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5])
    quantile_edges: list[float] = field(default_factory=lambda: [0.33, 0.67])
    w_min: float = 0.25
    cap: float = 2.0

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("tiers must be non-empty")
        if any(t <= 0.0 for t in self.tiers):
            raise ValueError("all tiers must be strictly positive")
        if len(self.quantile_edges) != len(self.tiers) - 1:
            raise ValueError("len(quantile_edges) must equal len(tiers) - 1")
        if not (0.0 < self.w_min <= 1.0 <= self.cap):
            raise ValueError(
                f"Require 0 < w_min <= 1.0 <= cap for feasible renormalization, "
                f"got w_min={self.w_min}, cap={self.cap}"
            )


@dataclass(slots=True)
class WeightedBlock:
    """Calibrated block with final gated & renormalized supervision weight."""

    calibrated: CalibratedBlock
    raw_weight: float
    weight: float
    gated_reason: str

    @property
    def token_count(self) -> int:
        return self.calibrated.span.token_count

    def to_dict(self) -> dict[str, Any]:
        sp = self.calibrated.span
        return {
            "block_id": sp.block_id,
            "uuid": sp.uuid,
            "turn_id": sp.turn_id,
            "region": sp.region,
            "start_token": sp.start_token,
            "end_token": sp.end_token,
            "token_count": sp.token_count,
            "mean_nll": round(sp.mean_nll, 6),
            "residual_nll": round(self.calibrated.residual_nll, 6),
            "raw_weight": round(self.raw_weight, 6),
            "weight": self.weight,
            "gated_reason": self.gated_reason,
        }


@dataclass(slots=True)
class ShardWeightResult:
    """Output of gated shard weighting with verified token-budget conservation."""

    blocks: list[WeightedBlock]
    total_tokens: int
    supervised_tokens: int
    zero_locked_tokens: int
    weighted_token_sum: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": len(self.blocks),
            "total_tokens": self.total_tokens,
            "supervised_tokens": self.supervised_tokens,
            "zero_locked_tokens": self.zero_locked_tokens,
            "weighted_token_sum": self.weighted_token_sum,
            "conservation_abs_error": abs(self.weighted_token_sum - self.supervised_tokens),
        }


def _empirical_thresholds(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    if not values or not edges:
        return []
    ordered = sorted(values)
    n = len(ordered)
    cuts: list[float] = []
    for q in edges:
        q_clamped = min(1.0, max(0.0, q))
        pos = q_clamped * (n - 1)
        lo = int(pos)
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        cuts.append(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)
    return cuts


def _assign_tier(residual: float, thresholds: Sequence[float], tiers: Sequence[float]) -> float:
    for idx, cut in enumerate(thresholds):
        if residual <= cut:
            return tiers[idx]
    return tiers[-1]


def _renormalize_bounded_weights(
    raw_weights: list[float],
    token_counts: list[int],
    eligible_mask: list[bool],
    w_min: float,
    cap: float,
) -> list[float]:
    """Project positive weights so sum(w_i * tok_i) == supervised_tokens and w_i in [w_min, cap]."""
    sup_tokens = sum(tok for tok, ok in zip(token_counts, eligible_mask, strict=True) if ok)
    if sup_tokens == 0:
        return [0.0] * len(raw_weights)

    raw_sum = sum(
        rw * tok for rw, tok, ok in zip(raw_weights, token_counts, eligible_mask, strict=True) if ok
    )
    direct_scale = sup_tokens / raw_sum
    all_in_bounds = all(
        w_min <= rw * direct_scale <= cap
        for rw, ok in zip(raw_weights, eligible_mask, strict=True)
        if ok
    )
    if all_in_bounds:
        return [
            (rw * direct_scale) if ok else 0.0
            for rw, ok in zip(raw_weights, eligible_mask, strict=True)
        ]

    pos_raw = [rw for rw, ok in zip(raw_weights, eligible_mask, strict=True) if ok]
    lo = w_min / max(pos_raw)
    hi = cap / min(pos_raw)
    target = float(sup_tokens)

    for _ in range(72):
        mid = 0.5 * (lo + hi)
        cur = sum(
            min(cap, max(w_min, mid * rw)) * tok
            for rw, tok, ok in zip(raw_weights, token_counts, eligible_mask, strict=True)
            if ok
        )
        if cur < target:
            lo = mid
        else:
            hi = mid

    alpha = 0.5 * (lo + hi)
    return [
        min(cap, max(w_min, alpha * rw)) if ok else 0.0
        for rw, ok in zip(raw_weights, eligible_mask, strict=True)
    ]


def compute_gated_weights(
    blocks: Sequence[CalibratedBlock],
    config: GatedWeightConfig | None = None,
) -> ShardWeightResult:
    """Assign correctness-gated discrete weights and renormalize across the shard."""
    cfg = config if config is not None else GatedWeightConfig()
    if not blocks:
        return ShardWeightResult([], 0, 0, 0, 0.0)

    clean_residuals = [
        cb.residual_nll
        for cb in blocks
        if cb.span.native_loss_mask == 1
        and cb.span.token_count > 0
        and not cb.is_error
        and not cb.is_risk
        and cb.is_verified_clean
    ]
    thresholds = _empirical_thresholds(clean_residuals, cfg.quantile_edges)
    conservative_unverified = min(1.0, max(cfg.w_min, min(cfg.tiers)))

    raw_weights: list[float] = []
    token_counts: list[int] = []
    eligible_mask: list[bool] = []
    reasons: list[str] = []

    for cb in blocks:
        tok = cb.span.token_count
        token_counts.append(tok)
        if tok <= 0 or cb.span.native_loss_mask == 0:
            raw_weights.append(0.0)
            eligible_mask.append(False)
            reasons.append("native_mask_zero")
        elif cb.is_error:
            raw_weights.append(0.0)
            eligible_mask.append(False)
            reasons.append("error_locked_zero")
        elif cb.is_risk:
            raw_weights.append(0.0)
            eligible_mask.append(False)
            reasons.append("risk_locked_zero")
        elif cb.is_verified_clean:
            tier_w = _assign_tier(cb.residual_nll, thresholds, cfg.tiers)
            clamped = min(cfg.cap, max(cfg.w_min, tier_w))
            raw_weights.append(clamped)
            eligible_mask.append(True)
            reasons.append("verified_clean_tier")
        else:
            raw_weights.append(min(cfg.cap, max(cfg.w_min, conservative_unverified)))
            eligible_mask.append(True)
            reasons.append("unverified_conservative")

    final_weights = _renormalize_bounded_weights(
        raw_weights=raw_weights,
        token_counts=token_counts,
        eligible_mask=eligible_mask,
        w_min=cfg.w_min,
        cap=cfg.cap,
    )

    weighted_out: list[WeightedBlock] = []
    total_tok = 0
    sup_tok = 0
    weighted_sum = 0.0

    for cb, rw, fw, ok, reason in zip(
        blocks, raw_weights, final_weights, eligible_mask, reasons, strict=True
    ):
        t_cnt = cb.span.token_count
        total_tok += t_cnt
        if ok:
            sup_tok += t_cnt
        else:
            if fw != 0.0:
                raise AssertionError(f"Gated block {cb.span.block_id} escaped 0.0 lock: {fw}")
        weighted_sum += fw * t_cnt
        weighted_out.append(
            WeightedBlock(
                calibrated=cb,
                raw_weight=rw,
                weight=fw,
                gated_reason=reason,
            )
        )

    if abs(weighted_sum - sup_tok) >= 1e-6:
        raise AssertionError(f"Renormalization conservation failed: {weighted_sum} vs {sup_tok}")

    return ShardWeightResult(
        blocks=weighted_out,
        total_tokens=total_tok,
        supervised_tokens=sup_tok,
        zero_locked_tokens=total_tok - sup_tok,
        weighted_token_sum=weighted_sum,
    )
