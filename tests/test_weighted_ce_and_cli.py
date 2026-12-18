"""Tests for PyTorch weighted_ce (Invariant #6), CLI subcommands, and synthetic generator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from trajfactory.cli import main as cli_main
from trajfactory.train.weighted_ce import renormalize_token_weights, weighted_cross_entropy


def test_invariant6_all_zero_mask_and_all_ignored_targets_finite_zero_grad() -> None:
    """Hard Invariant #6a: All-zero mask returns finite 0.0 loss and exact zero-NaN gradients."""
    logits = torch.randn(3, 7, 16, requires_grad=True)
    targets = torch.full((3, 7), -100, dtype=torch.long)
    weights = torch.zeros(3, 7, dtype=torch.float32)

    for mode in ("weight_mean", "supervised_mean", "sum"):
        if logits.grad is not None:
            logits.grad.zero_()
        loss = weighted_cross_entropy(logits, targets, weights, reduction=mode)  # type: ignore[arg-type]
        assert torch.isfinite(loss)
        assert float(loss.item()) == 0.0
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert float(logits.grad.abs().max().item()) == 0.0


def test_invariant6_extreme_logits_corners_and_fp16_stability() -> None:
    """Hard Invariant #6b: Extreme [-1e4, +1e4] logits produce finite loss and zero-NaN grads."""
    logits_32 = torch.tensor(
        [
            [[1e4, -1e4, 1e4, -1e4], [-1e4, 1e4, -1e4, 1e4]],
            [[1e4, 1e4, -1e4, -1e4], [-1e4, -1e4, -1e4, 1e4]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([[1, -100], [3, 0]], dtype=torch.long)
    weights = torch.tensor([[1.5, 0.0], [0.5, 0.0]], dtype=torch.float32)

    loss = weighted_cross_entropy(logits_32, targets, weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits_32.grad is not None
    assert torch.isfinite(logits_32.grad).all()
    # Masked position (0, 1) and zero-weight position (1, 1) must have exact 0.0 gradient!
    assert float(logits_32.grad[0, 1].abs().max().item()) == 0.0
    assert float(logits_32.grad[1, 1].abs().max().item()) == 0.0

    # Also verify bfloat16 extreme [-1e4, +1e4] stability via FP32 internal upcast
    logits_bf16 = logits_32.detach().to(torch.bfloat16).requires_grad_(True)
    loss_bf16 = weighted_cross_entropy(logits_bf16, targets, weights)
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    assert logits_bf16.grad is not None
    assert torch.isfinite(logits_bf16.grad).all()


@given(
    batch=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=8),
    vocab=st.integers(min_value=2, max_value=12),
    scale=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    zero_all=st.booleans(),
    seed=st.integers(min_value=0, max_value=10000),
)
@settings(max_examples=60)
def test_invariant6_property_extreme_logits_and_zero_masks_never_nan(
    batch: int,
    seq_len: int,
    vocab: int,
    scale: float,
    zero_all: bool,
    seed: int,
) -> None:
    """Hard Invariant #6 property test across random shapes, [-1e4, +1e4] scales, and masks."""
    gen = torch.Generator().manual_seed(seed)
    raw = torch.empty((batch, seq_len, vocab)).uniform_(-1.0, 1.0, generator=gen) * scale
    logits = raw.clamp(-1e4, 1e4).requires_grad_(True)
    targets = torch.randint(-1, vocab, (batch, seq_len), generator=gen)
    targets = torch.where(targets < 0, torch.full_like(targets, -100), targets)
    if zero_all:
        weights = torch.zeros((batch, seq_len), dtype=torch.float32)
    else:
        weights = torch.empty((batch, seq_len)).uniform_(0.0, 2.0, generator=gen)
        mask_drop = torch.rand((batch, seq_len), generator=gen) < 0.35
        weights = torch.where(mask_drop, torch.zeros_like(weights), weights)

    loss = weighted_cross_entropy(logits, targets, weights, reduction="weight_mean")
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()
    assert not torch.isinf(logits.grad).any()


def test_renormalization_gradient_equivalence_and_pytorch_ce_parity() -> None:
    torch.manual_seed(123)
    base_logits = torch.randn(2, 6, 10)
    targets = torch.tensor([[1, 4, -100, 2, 7, 0], [3, -100, 5, 8, 1, 9]], dtype=torch.long)
    raw_weights = torch.tensor([[0.5, 1.5, 2.0, 1.0, 0.0, 1.2], [0.8, 0.0, 1.6, 0.4, 1.0, 1.1]])

    # 1. Scale invariance: weight_mean(w) == weight_mean(7.3 * w) in both loss and grad
    l1 = base_logits.clone().requires_grad_(True)
    l2 = base_logits.clone().requires_grad_(True)
    loss_1 = weighted_cross_entropy(l1, targets, raw_weights, reduction="weight_mean")
    loss_2 = weighted_cross_entropy(l2, targets, raw_weights * 7.3, reduction="weight_mean")
    loss_1.backward()
    loss_2.backward()
    assert torch.allclose(loss_1, loss_2, atol=1e-6)
    assert l1.grad is not None and l2.grad is not None
    assert torch.allclose(l1.grad, l2.grad, atol=1e-6)

    # 2. Renormalization equivalence: supervised_mean(renorm(w)) == weight_mean(w)
    renorm_w = renormalize_token_weights(raw_weights, targets)
    active_count = int(((targets != -100) & (raw_weights > 0)).sum().item())
    assert abs(float(renorm_w.sum().item()) - active_count) < 1e-5

    l3 = base_logits.clone().requires_grad_(True)
    loss_3 = weighted_cross_entropy(l3, targets, renorm_w, reduction="supervised_mean")
    loss_3.backward()
    assert torch.allclose(loss_1, loss_3, atol=1e-6)
    assert l3.grad is not None
    assert torch.allclose(l1.grad, l3.grad, atol=1e-6)

    # 3. Uniform weights match standard F.cross_entropy(..., ignore_index=-100)
    l_uni = base_logits.clone().requires_grad_(True)
    l_ref = base_logits.clone().requires_grad_(True)
    uni_w = torch.ones_like(raw_weights)
    loss_uni = weighted_cross_entropy(l_uni, targets, uni_w, reduction="supervised_mean")
    loss_ref = F.cross_entropy(l_ref.reshape(-1, 10), targets.reshape(-1), ignore_index=-100)
    loss_uni.backward()
    loss_ref.backward()
    assert torch.allclose(loss_uni, loss_ref, atol=1e-6)
    assert l_uni.grad is not None and l_ref.grad is not None
    assert torch.allclose(l_uni.grad, l_ref.grad, atol=1e-6)


def test_weighted_ce_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="shape"):
        weighted_cross_entropy(torch.zeros(4), torch.zeros(4, dtype=torch.long), torch.ones(4))
    with pytest.raises(ValueError, match="mismatch"):
        weighted_cross_entropy(torch.zeros(4, 5), torch.zeros(3, dtype=torch.long), torch.ones(4))
    with pytest.raises(ValueError, match="non-negative"):
        weighted_cross_entropy(
            torch.zeros(2, 5),
            torch.zeros(2, dtype=torch.long),
            torch.tensor([1.0, -0.1]),
        )


def _generate_cli_fixture(tmp_path: Path, count: int = 40) -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[1]
    gen_script = repo_root / "examples" / "gen_synthetic.py"
    cfg_path = repo_root / "config.example.yaml"
    synth_jsonl = tmp_path / f"synth_{count}.jsonl"
    proc = subprocess.run(
        [sys.executable, str(gen_script), "--output", str(synth_jsonl), "--count", str(count)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout)["written"] == count
    return synth_jsonl, cfg_path


def test_cli_mine_judge_and_window_subcommands(tmp_path: Path) -> None:
    synth_jsonl, cfg_path = _generate_cli_fixture(tmp_path, count=24)
    hits_p = tmp_path / "hits.jsonl"
    mine_sum_p = tmp_path / "mine_sum.json"
    rc_mine = cli_main(
        [
            "mine",
            "--input",
            str(synth_jsonl),
            "--output",
            str(hits_p),
            "--summary",
            str(mine_sum_p),
            "--workers",
            "1",
            "--config",
            str(cfg_path),
        ]
    )
    assert rc_mine == 0
    assert json.loads(mine_sum_p.read_text(encoding="utf-8"))["total_trajectories"] == 24

    judged_p = tmp_path / "judged.jsonl"
    annot_p = tmp_path / "annot.jsonl"
    rc_judge = cli_main(
        [
            "judge",
            "--input",
            str(synth_jsonl),
            "--output",
            str(judged_p),
            "--annotated-out",
            str(annot_p),
            "--mode",
            "mock",
        ]
    )
    assert rc_judge == 0

    win_p = tmp_path / "windows.jsonl"
    win_sum_p = tmp_path / "win_sum.json"
    rc_win = cli_main(
        [
            "window",
            "--input",
            str(annot_p),
            "--output",
            str(win_p),
            "--window-tokens",
            "4096",
            "--keep-recent",
            "2",
            "--summary",
            str(win_sum_p),
        ]
    )
    assert rc_win == 0
    w_sum = json.loads(win_sum_p.read_text(encoding="utf-8"))
    assert w_sum["input_supervised_tokens"] == w_sum["output_supervised_tokens"]


def test_cli_split_weight_and_pipeline_subcommands(tmp_path: Path) -> None:
    synth_jsonl, cfg_path = _generate_cli_fixture(tmp_path, count=40)
    split_dir = tmp_path / "split_out"
    rc_split = cli_main(
        [
            "split",
            "--input",
            str(synth_jsonl),
            "--out-dir",
            str(split_dir),
            "--val-ratio",
            "0.15",
            "--seed",
            "42",
        ]
    )
    assert rc_split == 0
    assert (
        json.loads((split_dir / "split_summary.json").read_text(encoding="utf-8"))["overlap_count"]
        == 0
    )

    sft_p = tmp_path / "train_sft.jsonl"
    sc_p = tmp_path / "train.sidecar.jsonl"
    w_sum_p = tmp_path / "w_sum.json"
    rc_weight = cli_main(
        [
            "weight",
            "--input",
            str(split_dir / "train.jsonl"),
            "--out-sft",
            str(sft_p),
            "--out-sidecar",
            str(sc_p),
            "--summary",
            str(w_sum_p),
        ]
    )
    assert rc_weight == 0
    assert json.loads(w_sum_p.read_text(encoding="utf-8"))["reconciliation"]["ok"] is True

    pipe_dir = tmp_path / "pipe_out"
    rc_pipe = cli_main(
        [
            "pipeline",
            "--input",
            str(synth_jsonl),
            "--out-dir",
            str(pipe_dir),
            "--nll-source",
            "placeholder",
            "--config",
            str(cfg_path),
        ]
    )
    assert rc_pipe == 0
    pipe_rep = json.loads((pipe_dir / "pipeline_report.json").read_text(encoding="utf-8"))
    assert pipe_rep["split"]["overlap_count"] == 0
    assert pipe_rep["train_weight"]["nll_source"] == "placeholder"
    assert pipe_rep["train_weight"]["reconciliation"]["ok"] is True
    assert pipe_rep["val_weight"]["reconciliation"]["ok"] is True


def test_cli_missing_config_file_raises(tmp_path: Path) -> None:
    from trajfactory.cli import load_config

    assert load_config(None) == {}
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_cli_weight_standalone_on_unannotated_trajectories(tmp_path: Path) -> None:
    from trajfactory.schema import Trajectory, Turn, write_trajectories_jsonl

    raw_p = tmp_path / "raw_unannot.jsonl"
    t = Trajectory(
        uuid="raw_1",
        turns=[
            Turn(turn_id=0, role="user", content="Write helper"),
            Turn(turn_id=1, role="assistant", reasoning="plan", content="Here is helper."),
        ],
    )
    write_trajectories_jsonl([t], raw_p)
    out_sft = tmp_path / "out_sft.jsonl"
    out_sc = tmp_path / "out_sc.jsonl"
    assert (
        cli_main(
            [
                "weight",
                "--input",
                str(raw_p),
                "--out-sft",
                str(out_sft),
                "--out-sidecar",
                str(out_sc),
            ]
        )
        == 0
    )
    sft_obj = json.loads(out_sft.read_text(encoding="utf-8").splitlines()[0])
    assert set(sft_obj.keys()) == {"uuid", "messages", "tools"}
