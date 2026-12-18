"""Unit tests for Trajectory, Turn, ToolCall, ToolReceipt, validation, and 3-field ChatML export."""

from __future__ import annotations

from pathlib import Path

import pytest

from trajfactory.schema import (
    ToolCall,
    ToolReceipt,
    Trajectory,
    Turn,
    read_trajectories_jsonl,
    tokenize_text,
    write_sft_jsonl,
    write_trajectories_jsonl,
)


def _sample_trajectory() -> Trajectory:
    tc = ToolCall(call_id="call_1", name="read_file", arguments={"path": "src/app.py"})
    rc = ToolReceipt(call_id="call_1", name="read_file", output="print('ok')\n", exit_code=0)
    turns = [
        Turn(turn_id=0, role="system", content="System instructions."),
        Turn(turn_id=1, role="user", content="Inspect src/app.py."),
        Turn(turn_id=2, role="assistant", reasoning="Reading file.", content="", tool_calls=[tc]),
        Turn(turn_id=3, role="tool", content=rc.output, receipts=[rc]),
        Turn(turn_id=4, role="assistant", reasoning="Done.", content="File prints ok."),
    ]
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    return Trajectory(uuid="traj_01", turns=turns, tools=tools, metadata={"domain": "swe"})


def test_tokenize_text_handles_chatml_tags() -> None:
    toks = tokenize_text("<|im_start|>assistant\n<think>check x_1</think><|im_end|>")
    assert toks[0] == "<|im_start|>"
    assert "<think>" in toks
    assert "</think>" in toks
    assert toks[-1] == "<|im_end|>"
    assert tokenize_text("") == []


def test_tool_call_dict_and_raw_string_arguments() -> None:
    tc_dict = ToolCall(call_id="c1", name="bash", arguments={"command": "pytest -q"})
    assert tc_dict.arguments_dict() == {"command": "pytest -q"}
    assert '"command"' in tc_dict.arguments_json()
    chatml = tc_dict.to_chatml()
    assert chatml["id"] == "c1"
    assert ToolCall.from_dict(chatml).arguments_dict() == {"command": "pytest -q"}

    tc_raw = ToolCall(call_id="c2", name="custom", arguments="not-json")
    assert tc_raw.arguments_dict() == {"_raw": "not-json"}
    tc_list = ToolCall(call_id="c3", name="custom", arguments="[1, 2]")
    assert tc_list.arguments_dict() == {"_value": [1, 2]}


def test_tool_receipt_roundtrip() -> None:
    rc = ToolReceipt(
        call_id="c1",
        name="edit_file",
        output="patched",
        exit_code=0,
        diff="--- a/x\n+++ b/x\n",
        duration_ms=42,
    )
    restored = ToolReceipt.from_dict(rc.to_dict())
    assert restored == rc


def test_turn_role_and_loss_mask_invariants() -> None:
    user_turn = Turn(turn_id=0, role="user", content="hello", loss_mask=1)
    assert user_turn.loss_mask == 0
    asst_turn = Turn(turn_id=1, role="assistant", content="world")
    assert asst_turn.loss_mask == 1

    with pytest.raises(ValueError, match="Invalid role"):
        Turn(turn_id=0, role="moderator", content="x")
    with pytest.raises(ValueError, match="loss_mask"):
        Turn(turn_id=1, role="assistant", content="x", loss_mask=2)


def test_trajectory_empty_uuid_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Trajectory(uuid="   ", turns=[Turn(turn_id=0, role="user", content="hi")])


def test_trajectory_validates_orphan_and_unmatched_calls() -> None:
    traj = _sample_trajectory()
    assert traj.validate() == []
    traj.assert_valid()

    unmatched = Trajectory(
        uuid="bad_1",
        turns=[
            Turn(
                turn_id=0,
                role="assistant",
                tool_calls=[ToolCall(call_id="missing_rc", name="bash", arguments={})],
            )
        ],
    )
    assert any("Unmatched ToolCall" in e for e in unmatched.validate())

    orphan = Trajectory(
        uuid="bad_2",
        turns=[
            Turn(
                turn_id=0,
                role="tool",
                receipts=[ToolReceipt(call_id="ghost", name="bash", output="err")],
            )
        ],
    )
    with pytest.raises(ValueError, match="Orphan ToolReceipt"):
        orphan.assert_valid()


def test_trajectory_validates_duplicate_call_id_and_nll_length() -> None:
    tc = ToolCall(call_id="dup", name="bash", arguments={})
    rc = ToolReceipt(call_id="dup", name="bash", output="ok")
    t_asst = Turn(turn_id=0, role="assistant", content="hi", tool_calls=[tc, tc], token_nlls=[0.1])
    t_tool = Turn(turn_id=1, role="tool", receipts=[rc, rc])
    traj = Trajectory(uuid="bad_dup", turns=[t_asst, t_tool])
    errs = traj.validate()
    assert any("Duplicate ToolCall" in e for e in errs)
    assert any("Duplicate ToolReceipt" in e for e in errs)
    assert any("token_nlls length" in e for e in errs)


def test_strict_three_field_sft_export_and_chatml_roundtrip() -> None:
    traj = _sample_trajectory()
    sft_row = traj.to_sft_row()
    assert set(sft_row.keys()) == {"uuid", "messages", "tools"}
    assert "metadata" not in sft_row
    assert len(sft_row["messages"]) == 5

    parsed = Trajectory.from_chatml(sft_row)
    assert parsed.uuid == "traj_01"
    assert parsed.validate() == []
    assert parsed.turns[2].reasoning == "Reading file."
    assert parsed.turns[4].content == "File prints ok."


def test_bundled_assistant_receipts_serialize_to_chatml() -> None:
    tc = ToolCall(call_id="b1", name="bash", arguments={"command": "echo 1"})
    rc = ToolReceipt(call_id="b1", name="bash", output="1\n", exit_code=0)
    traj = Trajectory(
        uuid="bundled_1",
        turns=[
            Turn(turn_id=0, role="user", content="run echo"),
            Turn(turn_id=1, role="assistant", content="", tool_calls=[tc], receipts=[rc]),
        ],
    )
    msgs = traj.to_chatml_messages()
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[2]["tool_call_id"] == "b1"


def test_trajectory_token_and_step_accounting() -> None:
    traj = _sample_trajectory()
    assert traj.assistant_steps() == 2
    assert traj.total_tokens() > traj.supervised_tokens() > 0
    assert traj.call_map()["call_1"].name == "read_file"
    assert traj.receipt_map()["call_1"].exit_code == 0


def test_jsonl_streaming_read_and_write(tmp_path: Path) -> None:
    traj = _sample_trajectory()
    rich_p = tmp_path / "rich.jsonl"
    sft_p = tmp_path / "sft.jsonl"
    assert write_trajectories_jsonl([traj], rich_p) == 1
    assert write_sft_jsonl([traj], sft_p) == 1

    from_rich = read_trajectories_jsonl(rich_p)
    from_sft = read_trajectories_jsonl(sft_p)
    assert from_rich[0].uuid == traj.uuid
    assert from_sft[0].uuid == traj.uuid
    assert from_rich[0].metadata["domain"] == "swe"


def test_from_dict_rejects_unknown_mapping() -> None:
    with pytest.raises(ValueError, match="turns"):
        Trajectory.from_dict({"uuid": "x"})


def test_sft_row_sha256_determinism_and_sensitivity() -> None:
    t1 = _sample_trajectory()
    t2 = _sample_trajectory()
    assert t1.sft_row_sha256() == t2.sft_row_sha256()
    t2.turns[-1].content = "Changed summary."
    assert t1.sft_row_sha256() != t2.sft_row_sha256()


def test_turn_to_dict_and_from_dict_preserves_nlls_and_source_turn_id() -> None:
    t = Turn(turn_id=5, role="assistant", reasoning="r", content="c", source_turn_id=19)
    nlls = [0.25] * t.token_count()
    t.token_nlls = nlls
    restored = Turn.from_dict(t.to_dict())
    assert restored.source_turn_id == 19
    assert restored.token_nlls == nlls


def test_trajectory_validate_empty_turns_and_empty_call_ids() -> None:
    empty_traj = Trajectory(uuid="empty", turns=[])
    assert empty_traj.validate() == ["Trajectory has zero turns"]

    bad_ids = Trajectory(
        uuid="bad_ids",
        turns=[
            Turn(turn_id=0, role="assistant", tool_calls=[ToolCall(call_id="", name="bash")]),
            Turn(
                turn_id=1,
                role="tool",
                receipts=[ToolReceipt(call_id="", name="bash", output="x")],
            ),
        ],
    )
    errs = bad_ids.validate()
    assert any("empty call_id" in e for e in errs)
