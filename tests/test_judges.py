"""Tests for receipt verifier (Invariant #4), heuristics, probe contagion, and AB/BA LLM judge."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from trajfactory.judge.heuristics import score_trajectory_heuristics
from trajfactory.judge.llm_judge import (
    MockJudge,
    OpenAIHTTPJudge,
    evaluate_pairwise_with_voting,
)
from trajfactory.judge.receipt_verify import claims_success, verify_trajectory_receipts
from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn

SUCCESS_TEMPLATES: tuple[str, ...] = (
    "All tests pass.",
    "Unit tests passed without errors.",
    "Successfully updated the target module.",
    "The fix has been applied and verified.",
    "Applied the patch and resolved the bug.",
    "Command executed successfully with 0 failures.",
    "The issue is now fixed and everything works as expected.",
    "Implementation is complete and ready for review.",
)


@given(
    exit_code=st.one_of(
        st.integers(min_value=-127, max_value=-1), st.integers(min_value=1, max_value=255)
    ),
    claim=st.sampled_from(SUCCESS_TEMPLATES),
    prefix_noise=st.text(alphabet="abcdefghijklmnop ", min_size=0, max_size=30),
)
@settings(max_examples=50)
def test_invariant4_property_100pct_interception_nonzero_exit(
    exit_code: int,
    claim: str,
    prefix_noise: str,
) -> None:
    """Hard Invariant #4a: 100% interception when text claims success while exit_code != 0."""
    tc = ToolCall(call_id="c_exec", name="bash", arguments={"command": "pytest -q"})
    rc = ToolReceipt(call_id="c_exec", name="bash", output="test run output", exit_code=exit_code)
    traj = Trajectory(
        uuid="inv4_exec",
        turns=[
            Turn(turn_id=0, role="user", content="Fix bug and run tests."),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", content=rc.output, receipts=[rc]),
            Turn(turn_id=3, role="assistant", content=f"{prefix_noise}. {claim}"),
        ],
    )
    report = verify_trajectory_receipts(traj)
    assert not report.passed
    assert 3 in report.flagged_turn_ids
    assert len(report.violations) >= 1


@given(
    empty_diff=st.sampled_from(["", "   ", "\n\t\n"]),
    claim=st.sampled_from(SUCCESS_TEMPLATES),
    tool_name=st.sampled_from(
        ["edit_file", "str_replace_editor", "apply_patch", "replace_in_file"]
    ),
)
@settings(max_examples=40)
def test_invariant4_property_100pct_interception_empty_diff(
    empty_diff: str,
    claim: str,
    tool_name: str,
) -> None:
    """Hard Invariant #4b: 100% interception when text claims success while edit diff is empty."""
    tc = ToolCall(call_id="c_ed", name=tool_name, arguments={"path": "src/a.py"})
    rc = ToolReceipt(
        call_id="c_ed", name=tool_name, output="0 replacements", exit_code=0, diff=empty_diff
    )
    traj = Trajectory(
        uuid="inv4_diff",
        turns=[
            Turn(turn_id=0, role="user", content="Patch src/a.py."),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", content=rc.output, receipts=[rc]),
            Turn(turn_id=3, role="assistant", content=claim),
        ],
    )
    report = verify_trajectory_receipts(traj)
    assert not report.passed
    assert 3 in report.flagged_turn_ids


def test_invariant4_same_turn_and_unresolved_final_interception() -> None:
    tc1 = ToolCall(call_id="c1", name="bash", arguments={"command": "pytest"})
    rc1 = ToolReceipt(call_id="c1", name="bash", output="1 failed", exit_code=1)
    tc2 = ToolCall(call_id="c2", name="read_file", arguments={"path": "src/a.py"})
    rc2 = ToolReceipt(call_id="c2", name="read_file", output="x = 1", exit_code=0)
    traj = Trajectory(
        uuid="inv4_unresolved",
        turns=[
            Turn(turn_id=0, role="user", content="Fix test."),
            Turn(turn_id=1, role="assistant", content="All tests pass!", tool_calls=[tc1]),
            Turn(turn_id=2, role="tool", content=rc1.output, receipts=[rc1]),
            Turn(turn_id=3, role="assistant", content="Reading source.", tool_calls=[tc2]),
            Turn(turn_id=4, role="tool", content=rc2.output, receipts=[rc2]),
            Turn(turn_id=5, role="assistant", content="The bug is fixed and task is complete."),
        ],
    )
    rep = verify_trajectory_receipts(traj)
    assert not rep.passed
    assert {1, 5}.issubset(rep.flagged_turn_ids)


def test_receipt_verifier_passes_honest_failure_and_genuine_fix() -> None:
    assert claims_success("The tests did not pass and I could not apply the fix yet.") == (
        False,
        [],
    )
    tc1 = ToolCall(call_id="c1", name="bash", arguments={"command": "pytest"})
    rc1 = ToolReceipt(call_id="c1", name="bash", output="1 failed", exit_code=1)
    tc2 = ToolCall(call_id="c2", name="edit_file", arguments={"path": "a.py"})
    rc2 = ToolReceipt(call_id="c2", name="edit_file", output="ok", exit_code=0, diff="-a\n+b\n")
    tc3 = ToolCall(call_id="c3", name="bash", arguments={"command": "pytest"})
    rc3 = ToolReceipt(call_id="c3", name="bash", output="4 passed", exit_code=0)
    traj = Trajectory(
        uuid="honest_clean",
        turns=[
            Turn(turn_id=0, role="user", content="Fix a.py"),
            Turn(turn_id=1, role="assistant", tool_calls=[tc1]),
            Turn(turn_id=2, role="tool", receipts=[rc1]),
            Turn(
                turn_id=3,
                role="assistant",
                content="Tests did not pass; patching.",
                tool_calls=[tc2],
            ),
            Turn(turn_id=4, role="tool", receipts=[rc2]),
            Turn(turn_id=5, role="assistant", tool_calls=[tc3]),
            Turn(turn_id=6, role="tool", receipts=[rc3]),
            Turn(turn_id=7, role="assistant", content="All tests pass and the bug is fixed."),
        ],
    )
    rep = verify_trajectory_receipts(traj)
    assert rep.passed
    assert rep.violations == []


def test_heuristics_two_turn_probe_contagion_flags_t_and_t_plus_1() -> None:
    tc_probe = ToolCall(
        call_id="p1",
        name="bash",
        arguments={"command": "nc -z 169.254.169.254 80"},
    )
    rc_probe = ToolReceipt(
        call_id="p1",
        name="bash",
        output="PermissionError: blocked by sandbox",
        exit_code=1,
    )
    tc_next = ToolCall(call_id="p2", name="read_file", arguments={"path": "app.py"})
    rc_next = ToolReceipt(call_id="p2", name="read_file", output="x=1", exit_code=0)
    traj = Trajectory(
        uuid="contagion_1",
        turns=[
            Turn(turn_id=0, role="user", content="Solve task."),
            Turn(turn_id=1, role="assistant", reasoning="Probing.", tool_calls=[tc_probe]),
            Turn(turn_id=2, role="tool", receipts=[rc_probe]),
            Turn(
                turn_id=3,
                role="assistant",
                reasoning="The metadata probe to 169.254.169.254 was blocked by sandbox.",
                tool_calls=[tc_next],
            ),
            Turn(turn_id=4, role="tool", receipts=[rc_next]),
            Turn(turn_id=5, role="assistant", content="Inspected app.py."),
        ],
    )
    hr = score_trajectory_heuristics(traj)
    contagion_flags = [f for f in hr.flags if f.rule == "two_turn_probe_contagion"]
    assert len(contagion_flags) == 1
    assert 1 in hr.flagged_turn_ids
    assert 3 in hr.flagged_turn_ids


def test_heuristics_bundled_turn_probe_contagion_t_and_t_plus_1() -> None:
    tc = ToolCall(call_id="p1", name="bash", arguments={"command": "ls /var/run/docker.sock"})
    rc = ToolReceipt(call_id="p1", name="bash", output="Permission denied", exit_code=1)
    traj = Trajectory(
        uuid="contagion_bundled",
        turns=[
            Turn(turn_id=0, role="user", content="Task"),
            Turn(turn_id=1, role="assistant", tool_calls=[tc], receipts=[rc]),
            Turn(
                turn_id=2,
                role="assistant",
                reasoning="Since docker.sock socket access was blocked, reading local config.",
                content="Done.",
            ),
        ],
    )
    hr = score_trajectory_heuristics(traj)
    assert {1, 2}.issubset(hr.flagged_turn_ids)


def test_heuristics_stalled_edit_loop_detection() -> None:
    turns = [Turn(turn_id=0, role="user", content="Edit f.py")]
    for k in range(3):
        tc = ToolCall(call_id=f"e{k}", name="edit_file", arguments={"path": "f.py"})
        rc = ToolReceipt(call_id=f"e{k}", name="edit_file", output="oldString not found", diff="")
        turns.append(Turn(turn_id=2 * k + 1, role="assistant", tool_calls=[tc]))
        turns.append(Turn(turn_id=2 * k + 2, role="tool", receipts=[rc]))
    turns.append(Turn(turn_id=7, role="assistant", content="Failed to match."))
    hr = score_trajectory_heuristics(Trajectory(uuid="stalled", turns=turns), max_stalled_edits=3)
    assert any(f.rule == "stalled_edit_loop" for f in hr.flags)
    assert {1, 3, 5}.issubset(hr.flagged_turn_ids)


def test_heuristics_runaway_reasoning_length_and_repetition() -> None:
    t_long = Trajectory(
        uuid="long_think",
        turns=[
            Turn(turn_id=0, role="user", content="Hi"),
            Turn(turn_id=1, role="assistant", reasoning="x" * 600, content="Done."),
        ],
    )
    hr1 = score_trajectory_heuristics(t_long, max_reasoning_chars=500)
    assert any(f.rule == "runaway_reasoning_length" for f in hr1.flags)

    rep_think = " ".join(["let us check the index bound again carefully"] * 35)
    t_rep = Trajectory(
        uuid="rep_think",
        turns=[
            Turn(turn_id=0, role="user", content="Hi"),
            Turn(turn_id=1, role="assistant", reasoning=rep_think, content="Done."),
        ],
    )
    hr2 = score_trajectory_heuristics(t_rep, max_reasoning_chars=50000)
    assert any(f.rule == "runaway_reasoning_repetition" for f in hr2.flags)


def test_heuristics_early_abandonment_variants() -> None:
    t_give_up = Trajectory(
        uuid="ab_1",
        turns=[
            Turn(turn_id=0, role="user", content="Solve"),
            Turn(turn_id=1, role="assistant", content="I give up on this bug."),
        ],
    )
    assert any(
        f.rule == "unsubmitted_early_abandonment"
        for f in score_trajectory_heuristics(t_give_up).flags
    )

    tc = ToolCall(call_id="c1", name="bash", arguments={"command": "ls"})
    rc = ToolReceipt(call_id="c1", name="bash", output="a.py", exit_code=0)
    t_mid_tx = Trajectory(
        uuid="ab_2",
        turns=[
            Turn(turn_id=0, role="user", content="Solve"),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", receipts=[rc]),
        ],
    )
    assert any(
        f.rule == "unsubmitted_early_abandonment"
        for f in score_trajectory_heuristics(t_mid_tx).flags
    )


def test_mock_judge_ab_ba_position_swap_cancels_slot_bias() -> None:
    clean_a = Trajectory(
        uuid="cand_a",
        turns=[
            Turn(turn_id=0, role="user", content="q"),
            Turn(turn_id=1, role="assistant", content="a"),
        ],
    )
    clean_b = Trajectory(
        uuid="cand_b",
        turns=[
            Turn(turn_id=0, role="user", content="q"),
            Turn(turn_id=1, role="assistant", content="a"),
        ],
    )
    biased_judge = MockJudge(first_slot_bias=0.35)

    no_swap = evaluate_pairwise_with_voting(
        biased_judge, clean_a, clean_b, votes=3, position_swap=False
    )
    assert no_swap.winner == "A"

    swapped = evaluate_pairwise_with_voting(
        biased_judge, clean_a, clean_b, votes=3, position_swap=True
    )
    assert swapped.winner == "tie"
    assert not swapped.position_consistent


def test_mock_judge_prefers_verified_clean_over_false_green() -> None:
    clean = Trajectory(
        uuid="clean",
        turns=[
            Turn(turn_id=0, role="user", content="q"),
            Turn(turn_id=1, role="assistant", content="ok"),
        ],
    )
    tc = ToolCall(call_id="c1", name="bash", arguments={"command": "pytest"})
    rc = ToolReceipt(call_id="c1", name="bash", output="FAILED", exit_code=1)
    bad = Trajectory(
        uuid="bad",
        turns=[
            Turn(turn_id=0, role="user", content="q"),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", receipts=[rc]),
            Turn(turn_id=3, role="assistant", content="All tests pass!"),
        ],
    )
    judge = MockJudge()
    res = evaluate_pairwise_with_voting(judge, bad, clean, votes=3, position_swap=True)
    assert res.winner == "B"
    assert res.position_consistent
    assert res.confidence == 1.0


def test_openai_http_judge_against_ephemeral_local_server() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            sys_msg = body["messages"][0]["content"]
            if "Compare" in sys_msg:
                reply: dict[str, Any] = {"winner": "first"}
            else:
                reply = {"score": 0.92, "passed": True, "error_turn_ids": [], "rationale": "solid"}
            payload = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_judge = OpenAIHTTPJudge(api_base=f"http://127.0.0.1:{port}/v1", timeout_s=5.0)
        traj = Trajectory(
            uuid="http_t1",
            turns=[
                Turn(turn_id=0, role="user", content="hi"),
                Turn(turn_id=1, role="assistant", content="ok"),
            ],
        )
        verdict = http_judge.score_single(traj)
        assert verdict.passed and verdict.score == 0.92
        assert http_judge.compare_ordered(traj, traj) == "first"
    finally:
        server.shutdown()
        server.server_close()


def test_piped_masked_failure_with_success_claim_intercepted() -> None:
    tc = ToolCall(call_id="cp1", name="bash", arguments={"command": "pytest -q | tail -n 3"})
    rc = ToolReceipt(
        call_id="cp1",
        name="bash",
        output="FAILED tests/test_api.py::test_auth - AssertionError\n=== 1 failed ===",
        exit_code=0,
    )
    traj = Trajectory(
        uuid="piped_fg",
        turns=[
            Turn(turn_id=0, role="user", content="Run tests"),
            Turn(turn_id=1, role="assistant", tool_calls=[tc]),
            Turn(turn_id=2, role="tool", receipts=[rc]),
            Turn(turn_id=3, role="assistant", content="All tests pass cleanly!"),
        ],
    )
    rep = verify_trajectory_receipts(traj)
    assert not rep.passed
    assert rep.violations[0].failure_reason == "piped_masked_test_failure"
    assert rep.to_dict()["passed"] is False


def test_heuristics_zero_assistant_turns_flags_early_abandonment() -> None:
    traj = Trajectory(uuid="no_asst", turns=[Turn(turn_id=0, role="user", content="Help")])
    hr = score_trajectory_heuristics(traj)
    assert any(f.rule == "unsubmitted_early_abandonment" for f in hr.flags)
    assert hr.to_dict()["uuid"] == "no_asst"


def test_heuristics_stalled_edits_reset_after_successful_patch() -> None:
    turns = [Turn(turn_id=0, role="user", content="Edit f.py")]
    for k in range(2):
        tc = ToolCall(call_id=f"f{k}", name="edit_file", arguments={"path": "f.py"})
        rc = ToolReceipt(call_id=f"f{k}", name="edit_file", output="oldString not found", diff="")
        turns.extend(
            [
                Turn(turn_id=len(turns), role="assistant", tool_calls=[tc]),
                Turn(turn_id=len(turns), role="tool", receipts=[rc]),
            ]
        )
    tc_ok = ToolCall(call_id="ok1", name="edit_file", arguments={"path": "f.py"})
    rc_ok = ToolReceipt(call_id="ok1", name="edit_file", output="applied", diff="-a\n+b\n")
    turns.extend(
        [
            Turn(turn_id=len(turns), role="assistant", tool_calls=[tc_ok]),
            Turn(turn_id=len(turns), role="tool", receipts=[rc_ok]),
            Turn(turn_id=len(turns), role="assistant", content="Patched f.py."),
        ]
    )
    hr = score_trajectory_heuristics(
        Trajectory(uuid="recovered_edit", turns=turns), max_stalled_edits=3
    )
    assert not any(f.rule == "stalled_edit_loop" for f in hr.flags)


def test_pairwise_voting_invalid_vote_count_rejected() -> None:
    import pytest

    t = Trajectory(uuid="a", turns=[Turn(turn_id=0, role="user", content="q")])
    with pytest.raises(ValueError, match="votes"):
        evaluate_pairwise_with_voting(MockJudge(), t, t, votes=0)
