"""Tests for 6-region span partitioner, OLS calibration, gated weights (Inv #5), and sidecar."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn
from trajfactory.weight.block_nll import (
    REGIONS,
    BlockSpan,
    CalibratedBlock,
    calibrate_blocks_ols,
    extract_trajectory_blocks,
    partition_turn_spans,
)
from trajfactory.weight.gated_weights import GatedWeightConfig, compute_gated_weights
from trajfactory.weight.sidecar import (
    DEFAULT_ORTHOGONAL_STATUS,
    build_sidecar_records,
    read_sidecar_jsonl,
    reconcile_sft_and_sidecar,
    write_sidecar_jsonl,
)


def test_six_region_span_partitioner_emits_all_six_regions_and_exact_cover() -> None:
    tc = ToolCall(
        call_id="c1",
        name="edit_file",
        arguments={
            "path": "src/main.py",
            "old_str": "x = 1",
            "new_str": "x = 2",
            "description": "Update default threshold constant",
        },
    )
    rc = ToolReceipt(call_id="c1", name="edit_file", output="ok", exit_code=0, diff="-x=1\n+x=2\n")
    traj = Trajectory(
        uuid="reg_traj",
        turns=[
            Turn(turn_id=0, role="user", content="Update constant."),
            Turn(
                turn_id=1,
                role="assistant",
                reasoning="Need to update x in src/main.py.",
                content="Applying the constant update now.",
                tool_calls=[tc],
            ),
            Turn(turn_id=2, role="tool", content="ok", receipts=[rc]),
            Turn(
                turn_id=3,
                role="assistant",
                reasoning="Verified diff.",
                content="Updated x to 2 in src/main.py.",
            ),
        ],
    )
    spans = extract_trajectory_blocks(traj)
    observed_regions = {sp.region for sp in spans}
    assert observed_regions == set(REGIONS)
    assert sum(sp.token_count for sp in spans) == traj.total_tokens()
    for idx in range(len(spans) - 1):
        assert spans[idx].end_token == spans[idx + 1].start_token


@given(
    reasoning=st.text(min_size=0, max_size=60),
    content=st.text(min_size=0, max_size=60),
    is_final=st.booleans(),
)
@settings(max_examples=40)
def test_partition_turn_spans_exact_token_cover_on_arbitrary_strings(
    reasoning: str,
    content: str,
    is_final: bool,
) -> None:
    turn = Turn(turn_id=1, role="assistant", reasoning=reasoning, content=content)
    spans = partition_turn_spans(turn, is_final_summary=is_final)
    assert sum(s.token_count for s in spans) == turn.token_count()
    if spans:
        assert spans[0].start_token == 0
        assert spans[-1].end_token == turn.token_count()


def test_within_group_ols_recovers_exact_linear_length_horizon_model() -> None:
    b0, b1, b2, b3 = 1.25, -0.18, 0.22, 0.35
    spans: list[BlockSpan] = []
    configs = [
        (10, 2, False),
        (25, 3, False),
        (60, 5, True),
        (120, 8, True),
        (40, 2, True),
        (90, 6, False),
        (15, 7, False),
        (200, 4, True),
    ]
    for i, (toks, steps, is_spl) in enumerate(configs):
        exact_y = b0 + b1 * math.log(toks) + b2 * math.log(steps) + b3 * (1.0 if is_spl else 0.0)
        spans.append(
            BlockSpan(
                uuid=f"u{i}",
                turn_id=1,
                block_id=f"b{i}",
                region="think",
                start_token=0,
                end_token=toks,
                token_count=toks,
                mean_nll=exact_y,
                steps=steps,
                is_split=is_spl,
                native_loss_mask=1,
                group_key="swe:think",
            )
        )

    calibrated, models = calibrate_blocks_ols(spans, ridge_lambda=1e-10)
    m = models["swe:think"]
    assert abs(m.intercept - b0) < 1e-5
    assert abs(m.coef_log_tokens - b1) < 1e-5
    assert abs(m.coef_log_steps - b2) < 1e-5
    assert abs(m.coef_is_split - b3) < 1e-5
    # Group mean residual is 0.0 and individual noiseless residuals ~ 0.0
    assert abs(sum(cb.residual_nll for cb in calibrated)) < 1e-9
    assert all(abs(cb.residual_nll) < 1e-5 for cb in calibrated)


def _make_calibrated_block(
    idx: int,
    toks: int,
    res_nll: float,
    mask: int,
    is_err: bool,
    is_rsk: bool,
    is_clean: bool = True,
) -> CalibratedBlock:
    sp = BlockSpan(
        uuid="u_test",
        turn_id=idx,
        block_id=f"blk_{idx}",
        region="text",
        start_token=0,
        end_token=toks,
        token_count=toks,
        mean_nll=1.0 + res_nll,
        steps=3,
        is_split=False,
        native_loss_mask=mask,
    )
    return CalibratedBlock(
        span=sp,
        predicted_nll=1.0,
        residual_nll=res_nll,
        is_error=is_err,
        is_risk=is_rsk,
        is_verified_clean=is_clean and not is_err and not is_rsk,
    )


@given(
    specs=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=250),
            st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([0, 1]),
            st.booleans(),
            st.booleans(),
            st.booleans(),
        ),
        min_size=1,
        max_size=40,
    ),
    w_min=st.floats(min_value=0.1, max_value=0.8),
    cap=st.floats(min_value=1.2, max_value=3.0),
)
@settings(max_examples=70)
def test_invariant5_property_gated_zero_lock_and_exact_renormalization(
    specs: list[tuple[int, float, int, bool, bool, bool]],
    w_min: float,
    cap: float,
) -> None:
    """Hard Invariant #5: Error/risk/masked locked to 0.0; sum(w * tok) == sup_tokens (<1e-6)."""
    blocks = [
        _make_calibrated_block(i, toks, res, mask, err, rsk, cln)
        for i, (toks, res, mask, err, rsk, cln) in enumerate(specs)
    ]
    cfg = GatedWeightConfig(
        tiers=[0.5, 1.0, 1.5], quantile_edges=[0.33, 0.67], w_min=w_min, cap=cap
    )
    res = compute_gated_weights(blocks, cfg)

    expected_sup = 0
    for wb in res.blocks:
        cb = wb.calibrated
        if cb.span.native_loss_mask == 0 or cb.is_error or cb.is_risk:
            assert wb.weight == 0.0
        else:
            expected_sup += wb.token_count
            assert w_min - 1e-12 <= wb.weight <= cap + 1e-12

    assert res.supervised_tokens == expected_sup
    actual_sum = sum(wb.weight * wb.token_count for wb in res.blocks)
    assert abs(actual_sum - res.supervised_tokens) < 1e-6


def test_gated_weights_config_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        GatedWeightConfig(tiers=[], quantile_edges=[])
    with pytest.raises(ValueError, match="strictly positive"):
        GatedWeightConfig(tiers=[-0.5, 1.0], quantile_edges=[0.5])
    with pytest.raises(ValueError, match="quantile_edges"):
        GatedWeightConfig(tiers=[0.5, 1.0, 1.5], quantile_edges=[0.5])
    with pytest.raises(ValueError, match="feasible renormalization"):
        GatedWeightConfig(tiers=[0.5, 0.8], quantile_edges=[0.5], w_min=0.2, cap=0.9)


def test_gated_weights_waterfilling_when_direct_scale_hits_cap() -> None:
    # Many low-tier tokens (1000 tokens at 0.3) and one tiny high-tier block (5 tokens at 1.9)
    # Direct scale ~ 1005 / 309.5 ~ 3.247 -> 1.9 * 3.247 = 6.17 > cap=1.5 -> triggers bisection!
    blocks = [_make_calibrated_block(i, 200, -1.0, 1, False, False, True) for i in range(5)]
    blocks.append(_make_calibrated_block(5, 5, 2.5, 1, False, False, True))
    cfg = GatedWeightConfig(tiers=[0.3, 1.0, 1.9], quantile_edges=[0.85, 0.90], w_min=0.2, cap=1.5)
    res = compute_gated_weights(blocks, cfg)
    assert all(0.2 <= b.weight <= 1.5 for b in res.blocks)
    assert abs(res.weighted_token_sum - res.supervised_tokens) < 1e-6


def test_sidecar_roundtrip_and_strict_reconciliation(tmp_path: Path) -> None:
    traj = Trajectory(
        uuid="sc_1",
        turns=[
            Turn(turn_id=0, role="user", content="Fix x"),
            Turn(turn_id=1, role="assistant", reasoning="check", content="Fixed x."),
        ],
    )
    spans = extract_trajectory_blocks(traj)
    cal, _ = calibrate_blocks_ols(spans)
    w_res = compute_gated_weights(cal)
    records = build_sidecar_records([traj], w_res.blocks)
    assert len(records) == 1
    assert records[0].status == DEFAULT_ORTHOGONAL_STATUS

    sc_path = tmp_path / "weights.sidecar.jsonl"
    assert write_sidecar_jsonl(records, sc_path) == 1
    loaded = read_sidecar_jsonl(sc_path)
    sft_row = traj.to_sft_row()

    rep = reconcile_sft_and_sidecar([sft_row], loaded)
    assert rep.ok and rep.errors == []

    # Mutating SFT row or adding extra top-level key must be caught!
    dirty_row = {**sft_row, "extra_field": 123}
    rep_dirty = reconcile_sft_and_sidecar([dirty_row], loaded)
    assert not rep_dirty.ok
    assert any("strict 3-field" in e for e in rep_dirty.errors)

    mutated_row = {
        "uuid": "sc_1",
        "messages": [{"role": "user", "content": "TAMPERED"}],
        "tools": [],
    }
    rep_tampered = reconcile_sft_and_sidecar([mutated_row], loaded)
    assert not rep_tampered.ok
    assert any("SHA-256 mismatch" in e for e in rep_tampered.errors)


def test_partition_turn_spans_with_explicit_token_nlls_and_raw_string_args() -> None:
    tc = ToolCall(call_id="c_raw", name="bash", arguments="pytest -q")
    turn = Turn(turn_id=1, role="assistant", reasoning="think", content="run", tool_calls=[tc])
    turn.token_nlls = [0.5] * turn.token_count()
    spans = partition_turn_spans(turn, nll_source="precomputed")
    assert sum(sp.token_count for sp in spans) == turn.token_count()
    assert all(abs(sp.mean_nll - 0.5) < 1e-9 for sp in spans)

    # Placeholder mode ignores precomputed token_nlls and uses deterministic hash placeholder
    ph_spans = partition_turn_spans(turn, nll_source="placeholder")
    assert sum(sp.token_count for sp in ph_spans) == turn.token_count()
    assert any(abs(sp.mean_nll - 0.5) > 1e-6 for sp in ph_spans)

    # Precomputed mode rejects missing token_nlls on supervised assistant turns
    turn_missing = Turn(turn_id=2, role="assistant", reasoning="think", content="no nlls")
    with pytest.raises(ValueError, match="precomputed"):
        partition_turn_spans(turn_missing, nll_source="precomputed")
    with pytest.raises(ValueError, match="Invalid nll_source"):
        partition_turn_spans(turn_missing, nll_source="bogus")


def test_calibrate_blocks_ols_empty_and_collinear_constant_split() -> None:
    cal_empty, mod_empty = calibrate_blocks_ols([])
    assert cal_empty == [] and mod_empty == {}

    # Constant steps=2 and constant is_split=False (collinear columns handled via slope ridge)
    spans = [
        BlockSpan(
            uuid=f"c{i}",
            turn_id=1,
            block_id=f"b{i}",
            region="text",
            start_token=0,
            end_token=10 + i * 5,
            token_count=10 + i * 5,
            mean_nll=1.0 + 0.1 * i,
            steps=2,
            is_split=False,
            native_loss_mask=1,
        )
        for i in range(6)
    ]
    calibrated, _ = calibrate_blocks_ols(spans)
    assert len(calibrated) == 6
    assert abs(sum(c.residual_nll for c in calibrated)) < 1e-8


def test_sidecar_reconcile_detects_missing_orphan_duplicate_and_length_mismatch() -> None:
    t1 = Trajectory(
        uuid="u1",
        turns=[
            Turn(turn_id=0, role="user", content="q"),
            Turn(turn_id=1, role="assistant", content="a"),
        ],
    )
    t2 = Trajectory(
        uuid="u2",
        turns=[
            Turn(turn_id=0, role="user", content="q2"),
            Turn(turn_id=1, role="assistant", content="a2"),
        ],
    )
    spans = extract_trajectory_blocks(t1)
    cal, _ = calibrate_blocks_ols(spans)
    w_res = compute_gated_weights(cal)
    sc1 = build_sidecar_records([t1], w_res.blocks)[0]

    # Missing sidecar for u2 + duplicate u1 in SFT rows
    rep = reconcile_sft_and_sidecar([t1.to_sft_row(), t1.to_sft_row(), t2.to_sft_row()], [sc1])
    assert not rep.ok
    assert any("Row count mismatch" in e for e in rep.errors)
    assert any("Duplicate SFT uuid" in e for e in rep.errors)
    assert any("Missing sidecar" in e for e in rep.errors)

    # Corrupted token_weights length
    sc1.token_weights = [1.0]
    rep_len = reconcile_sft_and_sidecar([t1.to_sft_row()], [sc1], check_shard_conservation=False)
    assert not rep_len.ok
    assert any("Token weight length mismatch" in e for e in rep_len.errors)


def test_gated_weights_empty_input_and_unverified_conservative_tier() -> None:
    empty_res = compute_gated_weights([])
    assert empty_res.total_tokens == 0 and empty_res.supervised_tokens == 0

    b_unver = _make_calibrated_block(0, 40, 1.8, mask=1, is_err=False, is_rsk=False, is_clean=False)
    b_lo = _make_calibrated_block(1, 40, -0.8, mask=1, is_err=False, is_rsk=False, is_clean=True)
    b_mid = _make_calibrated_block(2, 40, 0.1, mask=1, is_err=False, is_rsk=False, is_clean=True)
    b_hi = _make_calibrated_block(3, 40, 1.8, mask=1, is_err=False, is_rsk=False, is_clean=True)
    res = compute_gated_weights([b_unver, b_lo, b_mid, b_hi])
    assert res.blocks[0].gated_reason == "unverified_conservative"
    assert res.blocks[3].gated_reason == "verified_clean_tier"
    assert res.blocks[0].weight < res.blocks[3].weight
    assert abs(res.weighted_token_sum - res.supervised_tokens) < 1e-6
