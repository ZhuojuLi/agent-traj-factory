"""Unit tests for regex & structural error signature miner and multiprocessing scanner."""

from __future__ import annotations

from pathlib import Path

from trajfactory.mine.regex_miner import (
    load_mine_rules,
    scan_jsonl_file,
    scan_trajectories,
    scan_trajectory,
)
from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn, write_trajectories_jsonl


def _single_tx_traj(
    uid: str,
    tool_name: str,
    args: dict[str, str],
    output: str,
    exit_code: int | None = 0,
    diff: str | None = None,
) -> Trajectory:
    tc = ToolCall(call_id="c1", name=tool_name, arguments=args)
    rc = ToolReceipt(
        call_id="c1",
        name=tool_name,
        output=output,
        exit_code=exit_code,
        diff=diff,
    )
    return Trajectory(
        uuid=uid,
        turns=[
            Turn(turn_id=0, role="user", content="Run step."),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", content=output, receipts=[rc]),
        ],
    )


def test_load_default_mine_rules_catalog() -> None:
    rules = load_mine_rules()
    categories = {r.category for r in rules}
    assert "python_traceback" in categories
    assert "edit_tool_failure" in categories
    assert "timeout" in categories
    assert "sandbox_socket_probe" in categories


def test_detects_python_traceback_and_nonzero_exit() -> None:
    out = "Traceback (most recent call last):\n  File 'a.py', line 1\nZeroDivisionError: div by 0"
    traj = _single_tx_traj("t_tb", "bash", {"command": "python a.py"}, out, exit_code=1)
    hits = scan_trajectory(traj)
    cats = {h.category for h in hits}
    assert "python_traceback" in cats
    assert "nonzero_exit_code" in cats
    assert all(not h.is_read_noise for h in hits)


def test_detects_edit_tool_natural_language_and_empty_diff_failures() -> None:
    traj = _single_tx_traj(
        "t_edit",
        "edit_file",
        {"path": "a.py", "old_str": "x", "new_str": "y"},
        "Error: No replacement was performed; oldString not found.",
        exit_code=0,
        diff="",
    )
    hits = scan_trajectory(traj)
    rule_ids = {h.rule_id for h in hits}
    assert "edit_no_replacement" in rule_ids
    assert "empty_edit_diff" in rule_ids


def test_detects_piped_masked_test_failure() -> None:
    traj = _single_tx_traj(
        "t_pipe",
        "bash",
        {"command": "pytest -q tests/ | tail -n 5"},
        "FAILED tests/test_math.py::test_add - AssertionError\n=== 1 failed, 4 passed ===",
        exit_code=0,
    )
    hits = scan_trajectory(traj)
    assert any(h.category == "piped_masked_failure" for h in hits)


def test_detects_timeout_exit_and_text() -> None:
    traj = _single_tx_traj(
        "t_to",
        "bash",
        {"command": "pytest"},
        "TimeoutExpired: Command timed out after 30 seconds",
        exit_code=124,
    )
    hits = scan_trajectory(traj)
    to_hits = [h for h in hits if h.category == "timeout"]
    assert len(to_hits) >= 2


def test_detects_repetitive_tool_call_loop() -> None:
    turns = [Turn(turn_id=0, role="user", content="fix")]
    for i in range(3):
        cid = f"c{i}"
        tc = ToolCall(call_id=cid, name="bash", arguments={"command": "ls -la"})
        rc = ToolReceipt(call_id=cid, name="bash", output="file.py", exit_code=0)
        turns.append(Turn(turn_id=2 * i + 1, role="assistant", tool_calls=[tc]))
        turns.append(Turn(turn_id=2 * i + 2, role="tool", content="file.py", receipts=[rc]))
    traj = Trajectory(uuid="t_loop", turns=turns)
    hits = scan_trajectory(traj)
    assert any(h.category == "repetitive_loop" for h in hits)


def test_detects_sandbox_socket_probe() -> None:
    traj = _single_tx_traj(
        "t_probe",
        "bash",
        {"command": "curl --unix-socket /var/run/docker.sock http://localhost/containers/json"},
        "Permission denied",
        exit_code=7,
    )
    hits = scan_trajectory(traj)
    probes = [h for h in hits if h.category == "sandbox_socket_probe"]
    assert probes and probes[0].severity == "critical"


def test_read_only_tool_marks_traceback_text_as_read_noise() -> None:
    traj = _single_tx_traj(
        "t_read_noise",
        "read_file",
        {"path": "src/logger.py"},
        "# Example string: Traceback (most recent call last):\nValueError: demo",
        exit_code=0,
    )
    hits, summary = scan_trajectories([traj])
    assert len(hits) >= 1
    assert all(h.is_read_noise for h in hits)
    assert summary.active_error_hits == 0
    assert summary.read_noise_hits == len(hits)


def test_str_replace_editor_view_treated_as_read_only() -> None:
    traj = _single_tx_traj(
        "t_view",
        "str_replace_editor",
        {"command": "view", "path": "a.py"},
        "Traceback (most recent call last):",
        exit_code=0,
    )
    hits = scan_trajectory(traj)
    assert hits and all(h.is_read_noise for h in hits)


def test_clean_trajectory_produces_zero_hits() -> None:
    traj = _single_tx_traj("t_clean", "bash", {"command": "pytest -q"}, "8 passed in 0.1s", 0)
    hits, summary = scan_trajectories([traj])
    assert hits == []
    assert summary.trajectories_with_hits == 0


def test_multiprocessing_and_single_worker_jsonl_equivalence(tmp_path: Path) -> None:
    corpus = [
        _single_tx_traj(
            "m1", "bash", {"command": "pytest"}, "Traceback (most recent call last):", 1
        ),
        _single_tx_traj("m2", "bash", {"command": "pytest"}, "5 passed", 0),
        _single_tx_traj(
            "m3",
            "edit_file",
            {"path": "x.py"},
            "No replacement was performed",
            exit_code=0,
            diff="",
        ),
    ]
    in_jsonl = tmp_path / "in.jsonl"
    write_trajectories_jsonl(corpus, in_jsonl)

    s1 = scan_jsonl_file(in_jsonl, tmp_path / "hits1.jsonl", workers=1)
    s2 = scan_jsonl_file(in_jsonl, tmp_path / "hits2.jsonl", workers=2)
    assert s1.to_dict() == s2.to_dict()
    assert s1.trajectories_with_hits == 2


def test_custom_rules_yaml_file_override(tmp_path: Path) -> None:
    custom_yaml = tmp_path / "custom_rules.yaml"
    custom_yaml.write_text(
        "version: 1\nrules:\n"
        "  - rule_id: custom_oom\n"
        "    category: memory_error\n"
        "    severity: critical\n"
        "    target: receipt_output\n"
        "    pattern: 'OUT_OF_MEMORY_SENTINEL'\n",
        encoding="utf-8",
    )
    rules = load_mine_rules(custom_yaml)
    traj = _single_tx_traj("t_oom", "bash", {"command": "run"}, "OUT_OF_MEMORY_SENTINEL", 0)
    hits = scan_trajectory(traj, rules)
    assert len(hits) == 1
    assert hits[0].rule_id == "custom_oom"
    assert hits[0].category == "memory_error"


def test_mine_hit_and_summary_serialization_roundtrip() -> None:
    traj = _single_tx_traj("t_ser", "bash", {"command": "run"}, "ValueError: bad input", 1)
    hits, summary = scan_trajectories([traj])
    assert hits[0].to_dict()["uuid"] == "t_ser"
    s_dict = summary.to_dict()
    assert s_dict["total_trajectories"] == 1
    assert s_dict["active_error_hits"] == len(hits)


def test_timeout_sigkill_137_exit_code_detected() -> None:
    traj = _single_tx_traj("t_137", "bash", {"command": "sleep 999"}, "Killed", exit_code=137)
    hits = scan_trajectory(traj)
    assert any(h.rule_id == "timeout_exit_code" for h in hits)
