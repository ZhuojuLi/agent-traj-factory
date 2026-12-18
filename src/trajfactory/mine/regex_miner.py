"""Streaming and multiprocessing regex/structural error signature miner."""

from __future__ import annotations

import json
import multiprocessing as mp
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, iter_trajectories_jsonl

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "view_file", "open_file", "list_dir", "search_files", "grep_search"}
)
EDIT_TOOLS: frozenset[str] = frozenset(
    {"edit_file", "str_replace_editor", "apply_patch", "replace_in_file", "patch_file"}
)
_PIPED_TEST_CMD_RE = re.compile(
    r"\b(?:pytest|python3?\s+-m\s+pytest|unittest|cargo\s+test|go\s+test|npm\s+test)\b"
    r"[^|\n]*\|\s*(?:tail|head|grep|cat|tee|awk|sed)\b",
    re.IGNORECASE,
)
_TEST_FAIL_OUT_RE = re.compile(
    r"(?:\bFAILED\b|\bERROR\b|AssertionError|===+\s*\d+\s+failed)",
)


@dataclass(slots=True)
class MineRule:
    """Compiled regex signature rule."""

    rule_id: str
    category: str
    severity: str
    target: str
    pattern: str
    description: str = ""
    _compiled: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled = re.compile(self.pattern)


@dataclass(slots=True)
class MineHit:
    """Single detected error or risk signature hit in a trajectory."""

    uuid: str
    turn_id: int
    call_id: str
    rule_id: str
    category: str
    severity: str
    snippet: str
    is_read_noise: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "turn_id": self.turn_id,
            "call_id": self.call_id,
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "snippet": self.snippet,
            "is_read_noise": self.is_read_noise,
        }


@dataclass(slots=True)
class MineSummary:
    """Aggregated statistics across a mined trajectory stream."""

    total_trajectories: int
    trajectories_with_hits: int
    total_hits: int
    active_error_hits: int
    read_noise_hits: int
    by_category: dict[str, int]
    by_rule_id: dict[str, int]
    by_severity: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_trajectories": self.total_trajectories,
            "trajectories_with_hits": self.trajectories_with_hits,
            "total_hits": self.total_hits,
            "active_error_hits": self.active_error_hits,
            "read_noise_hits": self.read_noise_hits,
            "by_category": dict(self.by_category),
            "by_rule_id": dict(self.by_rule_id),
            "by_severity": dict(self.by_severity),
        }


def load_mine_rules(rules_path: str | Path | None = None) -> list[MineRule]:
    """Load and compile regex mining rules from YAML."""
    path = Path(rules_path) if rules_path is not None else Path(__file__).with_name("rules.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        MineRule(
            rule_id=str(item["rule_id"]),
            category=str(item["category"]),
            severity=str(item.get("severity", "error")),
            target=str(item.get("target", "receipt_output")),
            pattern=str(item["pattern"]),
            description=str(item.get("description", "")),
        )
        for item in raw.get("rules", [])
    ]


def _is_read_only_call(call: ToolCall | None, receipt: ToolReceipt) -> bool:
    name = (call.name if call is not None else receipt.name).lower()
    if name in READ_ONLY_TOOLS:
        return True
    if name == "str_replace_editor" and call is not None:
        return str(call.arguments_dict().get("command", "")).lower() == "view"
    return False


def _extract_command_str(call: ToolCall | None) -> str:
    if call is None:
        return ""
    args = call.arguments_dict()
    for key in ("command", "cmd", "script", "code", "_raw"):
        if key in args and isinstance(args[key], str):
            return args[key]
    return call.arguments_json()


def _check_structural_receipt(
    uuid: str,
    turn_id: int,
    call: ToolCall | None,
    rc: ToolReceipt,
    read_noise: bool,
) -> list[MineHit]:
    hits: list[MineHit] = []
    if rc.exit_code is not None and rc.exit_code != 0:
        if rc.exit_code in (124, 137):
            hits.append(
                MineHit(
                    uuid=uuid,
                    turn_id=turn_id,
                    call_id=rc.call_id,
                    rule_id="timeout_exit_code",
                    category="timeout",
                    severity="error",
                    snippet=f"exit_code={rc.exit_code}",
                    is_read_noise=False,
                )
            )
        hits.append(
            MineHit(
                uuid=uuid,
                turn_id=turn_id,
                call_id=rc.call_id,
                rule_id="structured_nonzero_exit",
                category="nonzero_exit_code",
                severity="error",
                snippet=f"exit_code={rc.exit_code}",
                is_read_noise=read_noise,
            )
        )
    cmd = _extract_command_str(call)
    if (rc.exit_code in (None, 0)) and _PIPED_TEST_CMD_RE.search(cmd):
        m = _TEST_FAIL_OUT_RE.search(rc.output)
        if m:
            hits.append(
                MineHit(
                    uuid=uuid,
                    turn_id=turn_id,
                    call_id=rc.call_id,
                    rule_id="piped_masked_test_failure",
                    category="piped_masked_failure",
                    severity="error",
                    snippet=m.group(0)[:120],
                    is_read_noise=False,
                )
            )
    tool_name = (call.name if call is not None else rc.name).lower()
    if tool_name in EDIT_TOOLS and rc.diff is not None and not rc.diff.strip():
        hits.append(
            MineHit(
                uuid=uuid,
                turn_id=turn_id,
                call_id=rc.call_id,
                rule_id="empty_edit_diff",
                category="edit_tool_failure",
                severity="error",
                snippet="empty diff on edit tool receipt",
                is_read_noise=False,
            )
        )
    return hits


def _detect_repetitive_loops(traj: Trajectory, min_repeats: int = 3) -> list[MineHit]:
    hits: list[MineHit] = []
    streak = 0
    prev_sig: tuple[str, str] | None = None
    for turn in traj.turns:
        for tc in turn.tool_calls:
            sig = (tc.name, tc.arguments_json())
            if sig == prev_sig:
                streak += 1
                if streak >= min_repeats:
                    hits.append(
                        MineHit(
                            uuid=traj.uuid,
                            turn_id=turn.turn_id,
                            call_id=tc.call_id,
                            rule_id="repetitive_tool_call_loop",
                            category="repetitive_loop",
                            severity="warning",
                            snippet=f"{tc.name} repeated {streak}x",
                            is_read_noise=False,
                        )
                    )
            else:
                prev_sig = sig
                streak = 1
    return hits


def scan_trajectory(traj: Trajectory, rules: list[MineRule] | None = None) -> list[MineHit]:
    """Scan a single Trajectory against compiled regex rules and structural detectors."""
    active_rules = rules if rules is not None else load_mine_rules()
    calls_by_id = traj.call_map()
    call_turn_id: dict[str, int] = {}
    for turn in traj.turns:
        for tc in turn.tool_calls:
            call_turn_id[tc.call_id] = turn.turn_id

    hits: list[MineHit] = []
    for turn in traj.turns:
        for tc in turn.tool_calls:
            call_text = f"{tc.name} {tc.arguments_json()}"
            for rule in active_rules:
                if rule.target == "call_and_receipt":
                    m = rule._compiled.search(call_text)
                    if m:
                        hits.append(
                            MineHit(
                                uuid=traj.uuid,
                                turn_id=turn.turn_id,
                                call_id=tc.call_id,
                                rule_id=rule.rule_id,
                                category=rule.category,
                                severity=rule.severity,
                                snippet=m.group(0)[:120],
                                is_read_noise=False,
                            )
                        )
        for rc in turn.receipts:
            origin_turn = call_turn_id.get(rc.call_id, turn.turn_id)
            call = calls_by_id.get(rc.call_id)
            read_noise = _is_read_only_call(call, rc)
            hits.extend(_check_structural_receipt(traj.uuid, origin_turn, call, rc, read_noise))
            for rule in active_rules:
                if rule.target in ("receipt_output", "call_and_receipt"):
                    m = rule._compiled.search(rc.output)
                    if m:
                        is_rn = read_noise and rule.category != "sandbox_socket_probe"
                        hits.append(
                            MineHit(
                                uuid=traj.uuid,
                                turn_id=origin_turn,
                                call_id=rc.call_id,
                                rule_id=rule.rule_id,
                                category=rule.category,
                                severity=rule.severity,
                                snippet=m.group(0)[:120],
                                is_read_noise=is_rn,
                            )
                        )
    hits.extend(_detect_repetitive_loops(traj))
    return hits


def _scan_raw_line_worker(payload: tuple[str, str | None]) -> tuple[str, list[dict[str, Any]]]:
    raw_line, rules_path = payload
    traj = Trajectory.from_dict(json.loads(raw_line))
    rules = load_mine_rules(rules_path)
    return traj.uuid, [h.to_dict() for h in scan_trajectory(traj, rules)]


def summarize_hits(total_trajectories: int, all_hits: Iterable[MineHit]) -> MineSummary:
    """Aggregate hit list into a MineSummary."""
    cat_counter: Counter[str] = Counter()
    rule_counter: Counter[str] = Counter()
    sev_counter: Counter[str] = Counter()
    hit_uuids: set[str] = set()
    total_hits = 0
    read_noise_hits = 0
    for h in all_hits:
        total_hits += 1
        hit_uuids.add(h.uuid)
        cat_counter[h.category] += 1
        rule_counter[h.rule_id] += 1
        sev_counter[h.severity] += 1
        if h.is_read_noise:
            read_noise_hits += 1
    return MineSummary(
        total_trajectories=total_trajectories,
        trajectories_with_hits=len(hit_uuids),
        total_hits=total_hits,
        active_error_hits=total_hits - read_noise_hits,
        read_noise_hits=read_noise_hits,
        by_category=dict(sorted(cat_counter.items())),
        by_rule_id=dict(sorted(rule_counter.items())),
        by_severity=dict(sorted(sev_counter.items())),
    )


def scan_trajectories(
    trajectories: Iterable[Trajectory],
    rules: list[MineRule] | None = None,
) -> tuple[list[MineHit], MineSummary]:
    """Scan an iterable of Trajectory objects and return (hits, summary)."""
    active_rules = rules if rules is not None else load_mine_rules()
    hits: list[MineHit] = []
    total = 0
    for traj in trajectories:
        total += 1
        hits.extend(scan_trajectory(traj, active_rules))
    return hits, summarize_hits(total, hits)


def scan_jsonl_file(
    input_path: str | Path,
    output_hits_path: str | Path | None = None,
    workers: int = 1,
    rules_path: str | Path | None = None,
) -> MineSummary:
    """Stream-scan a JSONL file (optionally across multiprocessing workers)."""
    in_path = Path(input_path)
    out_fh = None
    if output_hits_path is not None:
        out_p = Path(output_hits_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_fh = out_p.open("w", encoding="utf-8")

    collected: list[MineHit] = []
    total = 0
    try:
        if workers <= 1:
            rules = load_mine_rules(rules_path)
            for traj in iter_trajectories_jsonl(in_path):
                total += 1
                t_hits = scan_trajectory(traj, rules)
                for h in t_hits:
                    collected.append(h)
                    if out_fh is not None:
                        out_fh.write(json.dumps(h.to_dict(), ensure_ascii=False) + "\n")
        else:
            r_str = str(rules_path) if rules_path is not None else None
            with in_path.open("r", encoding="utf-8") as fh:
                payloads = [(ln.strip(), r_str) for ln in fh if ln.strip()]
            total = len(payloads)
            ctx = mp.get_context("spawn") if "fork" not in mp.get_all_start_methods() else mp
            with ctx.Pool(processes=workers) as pool:
                for _, raw_hits in pool.imap(_scan_raw_line_worker, payloads, chunksize=16):
                    for hd in raw_hits:
                        hit = MineHit(**hd)
                        collected.append(hit)
                        if out_fh is not None:
                            out_fh.write(json.dumps(hd, ensure_ascii=False) + "\n")
    finally:
        if out_fh is not None:
            out_fh.close()
    return summarize_hits(total, collected)
