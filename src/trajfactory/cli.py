"""Unified command-line interface: trajfactory {mine, judge, window, split, weight, pipeline}."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from trajfactory.judge.heuristics import score_trajectory_heuristics
from trajfactory.judge.llm_judge import JudgeVerdict, MockJudge, OpenAIHTTPJudge, TrajectoryJudge
from trajfactory.judge.receipt_verify import verify_trajectory_receipts
from trajfactory.mine.regex_miner import scan_jsonl_file, scan_trajectory
from trajfactory.schema import (
    Trajectory,
    read_trajectories_jsonl,
    write_sft_jsonl,
    write_trajectories_jsonl,
)
from trajfactory.weight.block_nll import BlockSpan, calibrate_blocks_ols, extract_trajectory_blocks
from trajfactory.weight.gated_weights import GatedWeightConfig, compute_gated_weights
from trajfactory.weight.sidecar import (
    build_sidecar_records,
    reconcile_sft_and_sidecar,
    write_sidecar_jsonl,
)
from trajfactory.window.atomic_window import WindowConfig, window_trajectories
from trajfactory.window.dedup_split import SplitConfig, split_train_val


def load_config(config_path: str | Path | None) -> dict[str, Any]:
    """Load YAML configuration dictionary or return empty defaults."""
    if config_path is None:
        return {}
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def _write_json(data: dict[str, Any], path: str | Path | None) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _build_judge(j_cfg: dict[str, Any], mode_override: str | None = None) -> TrajectoryJudge:
    mode = (mode_override or str(j_cfg.get("mode", "mock"))).lower()
    if mode == "http":
        return OpenAIHTTPJudge(
            api_base=str(j_cfg.get("api_base", "http://localhost:8000/v1")),
            model=str(j_cfg.get("model", "judge-model-example")),
            api_key_env=str(j_cfg.get("api_key_env", "TRAJFACTORY_JUDGE_API_KEY")),
            timeout_s=float(j_cfg.get("timeout_s", 30.0)),
        )
    return MockJudge()


def _annotate_trajectory_quality(
    trajectories: Sequence[Trajectory],
    j_cfg: dict[str, Any],
    mode_override: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run receipt verifier, heuristics, and judge, attaching source turn flags to metadata."""
    judge = _build_judge(j_cfg, mode_override)
    max_rc = int(j_cfg.get("max_reasoning_chars", 12000))
    max_se = int(j_cfg.get("max_stalled_edits", 3))

    rows: list[dict[str, Any]] = []
    rv_failed = 0
    probe_contagion = 0
    judge_passed = 0

    for traj in trajectories:
        rv = verify_trajectory_receipts(traj)
        hr = score_trajectory_heuristics(traj, max_reasoning_chars=max_rc, max_stalled_edits=max_se)
        verdict: JudgeVerdict = judge.score_single(traj)
        mine_hits = [h for h in scan_trajectory(traj) if not h.is_read_noise]

        if not rv.passed:
            rv_failed += 1
        if any(f.rule == "two_turn_probe_contagion" for f in hr.flags):
            probe_contagion += 1
        if verdict.passed:
            judge_passed += 1

        tid_to_src = {
            t.turn_id: (t.source_turn_id if t.source_turn_id is not None else t.turn_id)
            for t in traj.turns
        }
        err_src_tids = sorted(
            {tid_to_src.get(tid, tid) for tid in rv.flagged_turn_ids}
            | {tid_to_src.get(h.turn_id, h.turn_id) for h in mine_hits}
        )
        risk_src_tids = sorted(
            {tid_to_src.get(tid, tid) for tid in hr.flagged_turn_ids}
            | {tid_to_src.get(tid, tid) for tid in verdict.error_turn_ids}
        )

        traj.metadata["error_source_turn_ids"] = err_src_tids
        traj.metadata["risk_source_turn_ids"] = risk_src_tids
        traj.metadata["receipt_passed"] = rv.passed
        traj.metadata["judge_passed"] = verdict.passed

        rows.append(
            {
                "uuid": traj.uuid,
                "receipt_verification": rv.to_dict(),
                "heuristics": hr.to_dict(),
                "judge": verdict.to_dict(),
            }
        )

    summary = {
        "total_trajectories": len(trajectories),
        "receipt_verified_pass": len(trajectories) - rv_failed,
        "false_green_intercepted": rv_failed,
        "two_turn_probe_contagion_flagged": probe_contagion,
        "judge_passed": judge_passed,
    }
    return rows, summary


def _weight_and_export_shard(
    shard: Sequence[Trajectory],
    sft_path: Path,
    sidecar_path: Path,
    w_cfg: dict[str, Any],
    nll_source_override: str | None = None,
) -> dict[str, Any]:
    """Run 6-region span extraction, OLS calibration, gated weighting, and reconciliation."""
    nll_source = str(nll_source_override or w_cfg.get("nll_source", "auto"))
    all_spans: list[BlockSpan] = []
    err_lookup: dict[tuple[str, int], bool] = {}
    risk_lookup: dict[tuple[str, int], bool] = {}
    ver_lookup: dict[str, bool] = {}

    for traj in shard:
        all_spans.extend(extract_trajectory_blocks(traj, nll_source=nll_source))
        err_src = set(traj.metadata.get("error_source_turn_ids", []))
        rsk_src = set(traj.metadata.get("risk_source_turn_ids", []))
        if not err_src and not rsk_src and "receipt_passed" not in traj.metadata:
            rv = verify_trajectory_receipts(traj)
            hr = score_trajectory_heuristics(traj)
            hits = [h for h in scan_trajectory(traj) if not h.is_read_noise]
            for tid in rv.flagged_turn_ids | {h.turn_id for h in hits}:
                err_lookup[(traj.uuid, tid)] = True
            for tid in hr.flagged_turn_ids:
                risk_lookup[(traj.uuid, tid)] = True
            ver_lookup[traj.uuid] = rv.passed and not hr.flagged_turn_ids
        else:
            for turn in traj.turns:
                if turn.loss_mask == 1:
                    s_tid = turn.source_turn_id if turn.source_turn_id is not None else turn.turn_id
                    if s_tid in err_src:
                        err_lookup[(traj.uuid, turn.turn_id)] = True
                    if s_tid in rsk_src:
                        risk_lookup[(traj.uuid, turn.turn_id)] = True
            ver_lookup[traj.uuid] = bool(traj.metadata.get("judge_passed", True))

    ridge = float(w_cfg.get("ridge_lambda", 1e-6))
    calibrated, ols_models = calibrate_blocks_ols(
        all_spans,
        error_turn_lookup=err_lookup,
        risk_turn_lookup=risk_lookup,
        verified_uuid_lookup=ver_lookup,
        ridge_lambda=ridge,
    )
    g_cfg = GatedWeightConfig(
        tiers=[float(x) for x in w_cfg.get("tiers", [0.5, 1.0, 1.5])],
        quantile_edges=[float(x) for x in w_cfg.get("quantile_edges", [0.33, 0.67])],
        w_min=float(w_cfg.get("w_min", 0.25)),
        cap=float(w_cfg.get("cap", 2.0)),
    )
    shard_res = compute_gated_weights(calibrated, g_cfg)

    status_map: dict[str, dict[str, Any]] = defaultdict(dict)
    for traj in shard:
        if "receipt_passed" in traj.metadata:
            status_map[traj.uuid]["observation_verified"] = bool(traj.metadata["receipt_passed"])
        if "judge_passed" in traj.metadata:
            status_map[traj.uuid]["reasoning_verified"] = bool(traj.metadata["judge_passed"])

    sidecars = build_sidecar_records(shard, shard_res.blocks, status_by_uuid=status_map)
    write_sft_jsonl(shard, sft_path)
    write_sidecar_jsonl(sidecars, sidecar_path)

    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln]
    recon = reconcile_sft_and_sidecar(sft_rows, sidecars)
    if not recon.ok:
        raise RuntimeError(f"Sidecar reconciliation failed: {recon.errors}")

    return {
        "rows": len(shard),
        "nll_source": nll_source,
        "ols_groups_fitted": len(ols_models),
        "weights": shard_res.to_dict(),
        "reconciliation": recon.to_dict(),
    }


def _cmd_mine(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).get("mine", {})
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 1))
    rules_path = args.rules or cfg.get("rules_path")
    summary = scan_jsonl_file(
        input_path=args.input,
        output_hits_path=args.output,
        workers=workers,
        rules_path=rules_path,
    )
    _write_json(summary.to_dict(), args.summary)
    print(json.dumps(summary.to_dict(), ensure_ascii=False))
    return 0


def _cmd_judge(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).get("judge", {})
    trajectories = read_trajectories_jsonl(args.input)
    verdict_rows, summary = _annotate_trajectory_quality(trajectories, cfg, args.mode)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for row in verdict_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.annotated_out:
        write_trajectories_jsonl(trajectories, args.annotated_out)
    _write_json(summary, args.summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_window(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).get("window", {})
    w_cfg = WindowConfig(
        window_tokens=args.window_tokens or int(cfg.get("window_tokens", 4096)),
        keep_recent_transactions=(
            args.keep_recent
            if args.keep_recent is not None
            else int(cfg.get("keep_recent_transactions", 3))
        ),
        fold_head_chars=int(cfg.get("fold_head_chars", 240)),
        fold_tail_chars=int(cfg.get("fold_tail_chars", 240)),
        max_diag_lines=int(cfg.get("max_diag_lines", 12)),
    )
    trajectories = read_trajectories_jsonl(args.input)
    windows, summary = window_trajectories(trajectories, w_cfg)
    write_trajectories_jsonl(windows, args.output)
    _write_json(summary.to_dict(), args.summary)
    print(json.dumps(summary.to_dict(), ensure_ascii=False))
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).get("split", {})
    s_cfg = SplitConfig(
        val_ratio=args.val_ratio
        if args.val_ratio is not None
        else float(cfg.get("val_ratio", 0.1)),
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
        ngram_size=int(cfg.get("ngram_size", 13)),
        jaccard_threshold=float(cfg.get("jaccard_threshold", 0.80)),
    )
    trajectories = read_trajectories_jsonl(args.input)
    res = split_train_val(trajectories, s_cfg)
    out_dir = Path(args.out_dir)
    write_trajectories_jsonl(res.train, out_dir / "train.jsonl")
    write_trajectories_jsonl(res.val, out_dir / "val.jsonl")
    _write_json(res.to_dict(), out_dir / "split_summary.json")
    print(json.dumps(res.to_dict(), ensure_ascii=False))
    return 0


def _cmd_weight(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).get("weight", {})
    trajectories = read_trajectories_jsonl(args.input)
    report = _weight_and_export_shard(
        shard=trajectories,
        sft_path=Path(args.out_sft),
        sidecar_path=Path(args.out_sidecar),
        w_cfg=cfg,
        nll_source_override=args.nll_source,
    )
    _write_json(report, args.summary)
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mine_cfg = cfg.get("mine", {})
    mine_summary = scan_jsonl_file(
        input_path=args.input,
        output_hits_path=out_dir / "mine_hits.jsonl",
        workers=int(mine_cfg.get("workers", 1)),
        rules_path=mine_cfg.get("rules_path"),
    )

    trajectories = read_trajectories_jsonl(args.input)
    judge_rows, judge_summary = _annotate_trajectory_quality(trajectories, cfg.get("judge", {}))
    with (out_dir / "judge_verdicts.jsonl").open("w", encoding="utf-8") as fh:
        for row in judge_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    win_raw = cfg.get("window", {})
    w_cfg = WindowConfig(
        window_tokens=int(win_raw.get("window_tokens", 4096)),
        keep_recent_transactions=int(win_raw.get("keep_recent_transactions", 3)),
        fold_head_chars=int(win_raw.get("fold_head_chars", 240)),
        fold_tail_chars=int(win_raw.get("fold_tail_chars", 240)),
        max_diag_lines=int(win_raw.get("max_diag_lines", 12)),
    )
    windows, win_summary = window_trajectories(trajectories, w_cfg)
    write_trajectories_jsonl(windows, out_dir / "windows.jsonl")

    spl_raw = cfg.get("split", {})
    s_cfg = SplitConfig(
        val_ratio=float(spl_raw.get("val_ratio", 0.1)),
        seed=int(spl_raw.get("seed", 42)),
        ngram_size=int(spl_raw.get("ngram_size", 13)),
        jaccard_threshold=float(spl_raw.get("jaccard_threshold", 0.80)),
    )
    split_res = split_train_val(windows, s_cfg)

    w_raw = cfg.get("weight", {})
    train_weight_rep = _weight_and_export_shard(
        shard=split_res.train,
        sft_path=out_dir / "train_sft.jsonl",
        sidecar_path=out_dir / "train_weights.sidecar.jsonl",
        w_cfg=w_raw,
        nll_source_override=args.nll_source,
    )
    val_weight_rep = _weight_and_export_shard(
        shard=split_res.val,
        sft_path=out_dir / "val_sft.jsonl",
        sidecar_path=out_dir / "val_weights.sidecar.jsonl",
        w_cfg=w_raw,
        nll_source_override=args.nll_source,
    )

    full_report = {
        "mine": mine_summary.to_dict(),
        "judge": judge_summary,
        "window": win_summary.to_dict(),
        "split": split_res.to_dict(),
        "train_weight": train_weight_rep,
        "val_weight": val_weight_rep,
    }
    _write_json(full_report, out_dir / "pipeline_report.json")
    print(json.dumps(full_report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for all 6 trajfactory subcommands."""
    parser = argparse.ArgumentParser(
        prog="trajfactory",
        description="Modular trajectory refinement toolkit for multi-turn Agent post-training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine", help="Scan JSONL trajectories for error & probe signatures.")
    p_mine.add_argument("--input", required=True, help="Input trajectories JSONL path.")
    p_mine.add_argument("--output", required=True, help="Output hits JSONL path.")
    p_mine.add_argument("--summary", default=None, help="Optional summary JSON path.")
    p_mine.add_argument("--workers", type=int, default=None, help="Worker process count.")
    p_mine.add_argument("--rules", default=None, help="Custom rules.yaml path.")
    p_mine.add_argument("--config", default=None, help="Optional config YAML path.")
    p_mine.set_defaults(func=_cmd_mine)

    p_judge = sub.add_parser(
        "judge", help="Run receipt verifier, heuristics, and trajectory judge."
    )
    p_judge.add_argument("--input", required=True, help="Input trajectories JSONL path.")
    p_judge.add_argument("--output", required=True, help="Output verdicts JSONL path.")
    p_judge.add_argument("--annotated-out", default=None, help="Optional annotated JSONL path.")
    p_judge.add_argument("--summary", default=None, help="Optional summary JSON path.")
    p_judge.add_argument("--mode", choices=["mock", "http"], default=None, help="Judge backend.")
    p_judge.add_argument("--config", default=None, help="Optional config YAML path.")
    p_judge.set_defaults(func=_cmd_judge)

    p_win = sub.add_parser("window", help="Apply transaction-safe atomic windowing.")
    p_win.add_argument("--input", required=True, help="Input trajectories JSONL path.")
    p_win.add_argument("--output", required=True, help="Output windowed JSONL path.")
    p_win.add_argument("--window-tokens", type=int, default=None, help="Max tokens per window.")
    p_win.add_argument(
        "--keep-recent", type=int, default=None, help="Verbatim recent transactions."
    )
    p_win.add_argument("--summary", default=None, help="Optional summary JSON path.")
    p_win.add_argument("--config", default=None, help="Optional config YAML path.")
    p_win.set_defaults(func=_cmd_window)

    p_spl = sub.add_parser("split", help="Emit 0%-leakage connected-component Train/Val splits.")
    p_spl.add_argument("--input", required=True, help="Input windowed trajectories JSONL path.")
    p_spl.add_argument("--out-dir", required=True, help="Directory for train.jsonl and val.jsonl.")
    p_spl.add_argument("--val-ratio", type=float, default=None, help="Target validation ratio.")
    p_spl.add_argument("--seed", type=int, default=None, help="Deterministic split seed.")
    p_spl.add_argument("--config", default=None, help="Optional config YAML path.")
    p_spl.set_defaults(func=_cmd_split)

    p_wgt = sub.add_parser("weight", help="Calibrate block NLL, gate errors, and write sidecar.")
    p_wgt.add_argument("--input", required=True, help="Input trajectories JSONL path.")
    p_wgt.add_argument("--out-sft", required=True, help="Output strict 3-field SFT JSONL path.")
    p_wgt.add_argument("--out-sidecar", required=True, help="Output weight sidecar JSONL path.")
    p_wgt.add_argument("--summary", default=None, help="Optional weight summary JSON path.")
    p_wgt.add_argument(
        "--nll-source",
        choices=["auto", "placeholder", "precomputed"],
        default=None,
        help=(
            "Token NLL source: 'precomputed' (Turn.token_nlls), 'placeholder' (offline hash), "
            "or 'auto'."
        ),
    )
    p_wgt.add_argument("--config", default=None, help="Optional config YAML path.")
    p_wgt.set_defaults(func=_cmd_weight)

    p_pipe = sub.add_parser(
        "pipeline", help="Run end-to-end mine -> judge -> window -> split -> weight."
    )
    p_pipe.add_argument("--input", required=True, help="Input raw trajectories JSONL path.")
    p_pipe.add_argument("--out-dir", required=True, help="Output directory for all artifacts.")
    p_pipe.add_argument(
        "--nll-source",
        choices=["auto", "placeholder", "precomputed"],
        default=None,
        help=(
            "Token NLL source: 'precomputed' (Turn.token_nlls), 'placeholder' (offline hash), "
            "or 'auto'."
        ),
    )
    p_pipe.add_argument("--config", default=None, help="Optional config YAML path.")
    p_pipe.set_defaults(func=_cmd_pipeline)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `trajfactory`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
