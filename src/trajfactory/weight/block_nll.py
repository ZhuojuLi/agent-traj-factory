"""6-region span partitioner and within-group OLS length-residual NLL calibration."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from trajfactory.schema import ToolCall, Trajectory, Turn, tokenize_text

REGIONS: tuple[str, ...] = ("think", "text", "tool_name", "exec_args", "nl_summary", "format")
VALID_NLL_SOURCES: frozenset[str] = frozenset({"auto", "placeholder", "precomputed"})
_NL_ARG_KEYS: frozenset[str] = frozenset(
    {"description", "summary", "explanation", "rationale", "note", "comment"}
)
_REGION_BASE_NLL: dict[str, float] = {
    "think": 1.35,
    "text": 1.15,
    "tool_name": 0.45,
    "exec_args": 0.95,
    "nl_summary": 1.10,
    "format": 0.12,
}


@dataclass(slots=True)
class BlockSpan:
    """Contiguous token span within a turn assigned to one of the 6 structural regions."""

    uuid: str
    turn_id: int
    block_id: str
    region: str
    start_token: int
    end_token: int
    token_count: int
    mean_nll: float
    steps: int
    is_split: bool
    native_loss_mask: int
    group_key: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "turn_id": self.turn_id,
            "block_id": self.block_id,
            "region": self.region,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "token_count": self.token_count,
            "mean_nll": self.mean_nll,
            "steps": self.steps,
            "is_split": self.is_split,
            "native_loss_mask": self.native_loss_mask,
            "group_key": self.group_key,
        }


@dataclass(slots=True)
class OLSGroupModel:
    """Fitted OLS parameters for NLL ~ 1 + log(tokens) + log(steps) + is_split."""

    group_key: str
    sample_count: int
    intercept: float
    coef_log_tokens: float
    coef_log_steps: float
    coef_is_split: float

    def predict(self, token_count: int, steps: int, is_split: bool) -> float:
        x_tok = math.log(max(token_count, 1))
        x_stp = math.log(max(steps, 1))
        x_spl = 1.0 if is_split else 0.0
        return (
            self.intercept
            + self.coef_log_tokens * x_tok
            + self.coef_log_steps * x_stp
            + self.coef_is_split * x_spl
        )


@dataclass(slots=True)
class CalibratedBlock:
    """BlockSpan augmented with length/horizon-calibrated OLS predicted and residual NLL."""

    span: BlockSpan
    predicted_nll: float
    residual_nll: float
    is_error: bool = False
    is_risk: bool = False
    is_verified_clean: bool = True

    def to_dict(self) -> dict[str, Any]:
        out = self.span.to_dict()
        out.update(
            {
                "predicted_nll": self.predicted_nll,
                "residual_nll": self.residual_nll,
                "is_error": self.is_error,
                "is_risk": self.is_risk,
                "is_verified_clean": self.is_verified_clean,
            }
        )
        return out


def _estimate_synthetic_nll(
    tokens: list[str],
    region: str,
    steps: int,
    is_split: bool,
    salt: str,
) -> float:
    base = _REGION_BASE_NLL.get(region, 1.0)
    digest = hashlib.sha256(f"{salt}:{region}:{' '.join(tokens[:24])}".encode()).hexdigest()
    jitter = (int(digest[:8], 16) / 0xFFFFFFFF - 0.5) * 0.65
    len_term = -0.06 * math.log(max(len(tokens), 1))
    step_term = 0.04 * math.log(max(steps, 1))
    split_term = 0.05 if is_split else 0.0
    return max(0.02, round(base + len_term + step_term + split_term + jitter, 6))


def _partition_tool_call_segments(tc: ToolCall) -> list[tuple[str, list[str]]]:
    segs: list[tuple[str, list[str]]] = [("format", ["<tool_call>"])]
    name_toks = tokenize_text(tc.name)
    if name_toks:
        segs.append(("tool_name", name_toks))
    segs.append(("format", ["("]))

    if isinstance(tc.arguments, dict):
        segs.append(("format", ["{"]))
        items = sorted(tc.arguments.items(), key=lambda kv: kv[0])
        for idx, (k, v) in enumerate(items):
            suffix = ", " if idx + 1 < len(items) else ""
            chunk = (
                f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}{suffix}"
            )
            c_toks = tokenize_text(chunk)
            reg = "nl_summary" if k.lower() in _NL_ARG_KEYS else "exec_args"
            if c_toks:
                segs.append((reg, c_toks))
        segs.append(("format", ["}"]))
    else:
        raw_toks = tokenize_text(tc.arguments_json())
        if raw_toks:
            segs.append(("exec_args", raw_toks))

    segs.append(("format", [")", "</tool_call>"]))
    return segs


def _build_assistant_raw_segments(
    turn: Turn,
    is_final_summary: bool,
) -> list[tuple[str, list[str]]]:
    segs: list[tuple[str, list[str]]] = [("format", tokenize_text(f"<|im_start|>{turn.role}\n"))]
    if turn.reasoning:
        segs.append(("format", ["<think>"]))
        r_toks = tokenize_text(turn.reasoning)
        if r_toks:
            segs.append(("think", r_toks))
        segs.append(("format", ["</think>"]))
    if turn.content:
        c_toks = tokenize_text(turn.content)
        if c_toks:
            c_region = "nl_summary" if (is_final_summary and not turn.tool_calls) else "text"
            segs.append((c_region, c_toks))
    for tc in turn.tool_calls:
        segs.extend(_partition_tool_call_segments(tc))
    segs.append(("format", ["<|im_end|>"]))
    return [s for s in segs if s[1]]


def _merge_and_align_segments(
    raw_segs: list[tuple[str, list[str]]],
    total_turn_tokens: int,
) -> list[tuple[str, int, int]]:
    """Merge adjacent identical regions and guarantee exact cover of [0, total_turn_tokens)."""
    merged: list[tuple[str, int]] = []
    for reg, toks in raw_segs:
        if reg not in REGIONS:
            raise ValueError(f"Unknown region {reg!r}")
        if merged and merged[-1][0] == reg:
            merged[-1] = (reg, merged[-1][1] + len(toks))
        else:
            merged.append((reg, len(toks)))

    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for idx, (reg, length) in enumerate(merged):
        if cursor >= total_turn_tokens:
            break
        end = (
            total_turn_tokens if idx == len(merged) - 1 else min(total_turn_tokens, cursor + length)
        )
        if end > cursor:
            spans.append((reg, cursor, end))
            cursor = end
    if cursor < total_turn_tokens:
        spans.append(("format", cursor, total_turn_tokens))
    return spans


def partition_turn_spans(
    turn: Turn,
    traj_uuid: str = "traj",
    turn_offset: int = 0,
    steps: int = 1,
    is_split: bool = False,
    is_final_summary: bool = False,
    domain: str = "general",
    nll_source: str = "auto",
) -> list[BlockSpan]:
    """Partition a Turn into contiguous 6-region BlockSpans covering 100% of turn tokens."""
    if nll_source not in VALID_NLL_SOURCES:
        raise ValueError(
            f"Invalid nll_source {nll_source!r}; expected one of {sorted(VALID_NLL_SOURCES)}"
        )
    turn_tokens = turn.tokens()
    n_tok = len(turn_tokens)
    if n_tok == 0:
        return []

    has_real_nlls = turn.token_nlls is not None and len(turn.token_nlls) == n_tok
    if nll_source == "precomputed" and turn.role == "assistant" and turn.loss_mask == 1:
        if not has_real_nlls:
            raise ValueError(
                f"nll_source='precomputed' requires Turn.token_nlls of length {n_tok} on "
                f"supervised turn {turn.turn_id} of {traj_uuid!r}"
            )

    if turn.role != "assistant":
        raw_aligned = [("format", 0, n_tok)]
    else:
        raw_segs = _build_assistant_raw_segments(turn, is_final_summary=is_final_summary)
        raw_aligned = _merge_and_align_segments(raw_segs, n_tok)

    blocks: list[BlockSpan] = []
    for b_idx, (reg, local_s, local_e) in enumerate(raw_aligned):
        cnt = local_e - local_s
        if nll_source != "placeholder" and has_real_nlls and turn.token_nlls is not None:
            mean_nll = sum(turn.token_nlls[local_s:local_e]) / cnt
        elif nll_source == "precomputed":
            mean_nll = 0.0
        else:
            mean_nll = _estimate_synthetic_nll(
                turn_tokens[local_s:local_e],
                region=reg,
                steps=steps,
                is_split=is_split,
                salt=f"{traj_uuid}:{turn.turn_id}:{b_idx}",
            )
        blocks.append(
            BlockSpan(
                uuid=traj_uuid,
                turn_id=turn.turn_id,
                block_id=f"{traj_uuid}:t{turn.turn_id}:b{b_idx}",
                region=reg,
                start_token=turn_offset + local_s,
                end_token=turn_offset + local_e,
                token_count=cnt,
                mean_nll=mean_nll,
                steps=steps,
                is_split=is_split,
                native_loss_mask=int(turn.loss_mask or 0),
                group_key=f"{domain}:{reg}",
            )
        )
    return blocks


def extract_trajectory_blocks(traj: Trajectory, nll_source: str = "auto") -> list[BlockSpan]:
    """Extract contiguous 6-region BlockSpans across all turns of a Trajectory."""
    steps = max(1, traj.assistant_steps())
    domain = str(traj.metadata.get("domain") or "general")
    asst_indices = [i for i, t in enumerate(traj.turns) if t.role == "assistant"]
    has_tools = any(t.role == "tool" or t.receipts for t in traj.turns)
    last_asst_idx = asst_indices[-1] if (asst_indices and has_tools) else -1

    spans: list[BlockSpan] = []
    offset = 0
    for idx, turn in enumerate(traj.turns):
        t_spans = partition_turn_spans(
            turn=turn,
            traj_uuid=traj.uuid,
            turn_offset=offset,
            steps=steps,
            is_split=traj.is_split,
            is_final_summary=(idx == last_asst_idx),
            domain=domain,
            nll_source=nll_source,
        )
        spans.extend(t_spans)
        offset += turn.token_count()
    return spans


def _solve_linear_4x4(mat: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for 4x4 ridge-stabilized normal equations."""
    n = 4
    aug = [[*mat[r], rhs[r]] for r in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-15:
            continue
        for c in range(col, n + 1):
            aug[col][c] /= diag
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[r][n] for r in range(n)]


def _fit_group_ols(
    group_key: str, spans: Sequence[BlockSpan], ridge_lambda: float
) -> OLSGroupModel:
    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for sp in spans:
        x = [
            1.0,
            math.log(max(sp.token_count, 1)),
            math.log(max(sp.steps, 1)),
            1.0 if sp.is_split else 0.0,
        ]
        y = sp.mean_nll
        for r in range(4):
            xty[r] += x[r] * y
            for c in range(4):
                xtx[r][c] += x[r] * x[c]
    # Penalize slopes only so group mean residual equals 0.0 identically.
    for d in (1, 2, 3):
        xtx[d][d] += max(ridge_lambda, 1e-12)
    beta = _solve_linear_4x4(xtx, xty)
    return OLSGroupModel(
        group_key=group_key,
        sample_count=len(spans),
        intercept=beta[0],
        coef_log_tokens=beta[1],
        coef_log_steps=beta[2],
        coef_is_split=beta[3],
    )


def calibrate_blocks_ols(
    spans: Sequence[BlockSpan],
    error_turn_lookup: dict[tuple[str, int], bool] | None = None,
    risk_turn_lookup: dict[tuple[str, int], bool] | None = None,
    verified_uuid_lookup: dict[str, bool] | None = None,
    ridge_lambda: float = 1e-6,
    min_group_size: int = 4,
) -> tuple[list[CalibratedBlock], dict[str, OLSGroupModel]]:
    """Fit within-group OLS NLL ~ log(tokens) + log(steps) + is_split and emit residual NLLs."""
    if not spans:
        return [], {}

    err_map = error_turn_lookup or {}
    rsk_map = risk_turn_lookup or {}
    ver_map = verified_uuid_lookup or {}

    fit_pool = [sp for sp in spans if sp.native_loss_mask == 1] or list(spans)
    grouped: defaultdict[str, list[BlockSpan]] = defaultdict(list)
    by_region: defaultdict[str, list[BlockSpan]] = defaultdict(list)
    for sp in fit_pool:
        grouped[sp.group_key].append(sp)
        by_region[sp.region].append(sp)

    global_model = _fit_group_ols("__global__", fit_pool, ridge_lambda)
    region_models = {
        reg: _fit_group_ols(f"__region__:{reg}", r_spans, ridge_lambda)
        for reg, r_spans in by_region.items()
        if len(r_spans) >= min_group_size
    }
    models: dict[str, OLSGroupModel] = {}
    for gk, g_spans in grouped.items():
        if len(g_spans) >= min_group_size:
            models[gk] = _fit_group_ols(gk, g_spans, ridge_lambda)

    calibrated: list[CalibratedBlock] = []
    for sp in spans:
        model = models.get(sp.group_key) or region_models.get(sp.region) or global_model
        pred = model.predict(sp.token_count, sp.steps, sp.is_split)
        res = sp.mean_nll - pred
        key = (sp.uuid, sp.turn_id)
        is_err = bool(err_map.get(key, False))
        is_rsk = bool(rsk_map.get(key, False))
        is_clean = bool(ver_map.get(sp.uuid, True)) and not is_err and not is_rsk
        calibrated.append(
            CalibratedBlock(
                span=sp,
                predicted_nll=pred,
                residual_nll=res,
                is_error=is_err,
                is_risk=is_rsk,
                is_verified_clean=is_clean,
            )
        )
    all_models = {"__global__": global_model, **region_models, **models}
    return calibrated, all_models
