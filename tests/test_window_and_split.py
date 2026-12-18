"""Tests for atomic windowing (Invariants #1 & #2) and connected-component split (Invariant #3)."""

from __future__ import annotations

from collections import Counter

from hypothesis import given, settings
from hypothesis import strategies as st

from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn
from trajfactory.window.atomic_window import (
    WindowConfig,
    fold_output_text,
    group_atomic_transactions,
    window_trajectories,
    window_trajectory,
)
from trajfactory.window.dedup_split import (
    SplitConfig,
    compute_effective_task_hash,
    resolve_effective_task_text,
    split_train_val,
    strip_harness_boilerplate,
)


def _make_tx_traj(
    uid: str,
    tx_specs: list[tuple[int, int, int]],
) -> Trajectory:
    """Build a multi-turn trajectory from (num_parallel_calls, output_words, native_loss_mask)."""
    turns: list[Turn] = [
        Turn(turn_id=0, role="system", content="System prompt."),
        Turn(turn_id=1, role="user", content=f"Task prompt for {uid}."),
    ]
    call_seq = 0
    for step_idx, (n_calls, out_words, mask) in enumerate(tx_specs):
        tcs: list[ToolCall] = []
        rcs: list[ToolReceipt] = []
        for k in range(n_calls):
            cid = f"{uid}_c{call_seq}"
            call_seq += 1
            tcs.append(
                ToolCall(call_id=cid, name="bash", arguments={"command": f"echo {step_idx}_{k}"})
            )
            rcs.append(
                ToolReceipt(
                    call_id=cid,
                    name="bash",
                    output=" ".join(f"w{w}" for w in range(out_words)),
                    exit_code=0,
                )
            )
        turns.append(
            Turn(
                turn_id=len(turns),
                role="assistant",
                reasoning=f"step {step_idx} thought",
                content=f"step {step_idx} action",
                tool_calls=tcs,
                loss_mask=mask,
            )
        )
        for rc in rcs:
            turns.append(Turn(turn_id=len(turns), role="tool", content=rc.output, receipts=[rc]))
    return Trajectory(uuid=uid, turns=turns)


@given(
    tx_specs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=3),
            st.integers(min_value=2, max_value=80),
            st.sampled_from([0, 1]),
        ),
        min_size=1,
        max_size=9,
    ),
    window_tokens=st.integers(min_value=70, max_value=360),
    keep_recent=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=60)
def test_invariant1_and_2_property_atomic_pairs_and_exact_token_conservation(
    tx_specs: list[tuple[int, int, int]],
    window_tokens: int,
    keep_recent: int,
) -> None:
    """Hard Invariants #1, #2 & Budget: <= window_tokens, 0 split pairs, 100% token conservation."""
    traj = _make_tx_traj("prop_traj", tx_specs)
    traj.assert_valid()
    cfg = WindowConfig(
        window_tokens=window_tokens,
        keep_recent_transactions=keep_recent,
        fold_head_chars=30,
        fold_tail_chars=30,
    )
    windows, _, _ = window_trajectory(traj, cfg)
    assert len(windows) >= 1
    assert all(w.total_tokens() <= cfg.window_tokens for w in windows)

    # Invariant #1: Every emitted window has 0 orphan calls and 0 orphan receipts!
    for w in windows:
        assert w.validate() == []
        call_ids = {tc.call_id for t in w.turns for tc in t.tool_calls}
        receipt_ids = {rc.call_id for t in w.turns for rc in t.receipts}
        assert call_ids == receipt_ids

    # Invariant #2: Every supervisable (source_turn_id, token_offset) is supervised EXACTLY once!
    expected_tokens: dict[tuple[int, int], str] = {}
    native_masked_turns: set[int] = set()
    for t in traj.turns:
        src_id = t.source_turn_id if t.source_turn_id is not None else t.turn_id
        if t.role == "assistant" and t.loss_mask == 1:
            for offset, tok in enumerate(t.tokens()):
                expected_tokens[(src_id, offset)] = tok
        else:
            native_masked_turns.add(src_id)

    observed_counts: Counter[tuple[int, int]] = Counter()
    for w in windows:
        for t in w.turns:
            src_id = t.source_turn_id if t.source_turn_id is not None else t.turn_id
            if t.loss_mask == 1:
                assert t.role == "assistant"
                assert src_id not in native_masked_turns
                for offset, tok in enumerate(t.tokens()):
                    key = (src_id, offset)
                    assert expected_tokens[key] == tok
                    observed_counts[key] += 1

    assert set(observed_counts.keys()) == set(expected_tokens.keys())
    assert all(cnt == 1 for cnt in observed_counts.values())
    assert sum(w.supervised_tokens() for w in windows) == traj.supervised_tokens()


def test_dependency_safe_folding_preserves_historical_reads_of_active_edits() -> None:
    turns: list[Turn] = [
        Turn(turn_id=0, role="user", content="Refactor target.py"),
    ]
    # Turn 1-2: Early read of target.py (edited later in final transaction!)
    dep_content = "\n".join(f"def target_fn_{i}(): return {i}" for i in range(45))
    c_dep = ToolCall("c_dep", "read_file", {"path": "src/target.py"})
    r_dep = ToolReceipt("c_dep", "read_file", dep_content, exit_code=0)
    turns.extend(
        [
            Turn(turn_id=1, role="assistant", tool_calls=[c_dep]),
            Turn(turn_id=2, role="tool", content=dep_content, receipts=[r_dep]),
        ]
    )

    # Turn 3-4: Early verbose read of unrelated.py (NOT edited later -> should be folded!)
    unrel_content = "\n".join(
        [f"# unrelated line {i} filler text padding" for i in range(55)]
        + ["Traceback: diagnostic warning line in middle"]
        + [f"# unrelated tail line {i} filler" for i in range(30)]
    )
    c_unrel = ToolCall("c_unrel", "read_file", {"path": "src/unrelated.py"})
    r_unrel = ToolReceipt("c_unrel", "read_file", unrel_content, exit_code=0)
    turns.extend(
        [
            Turn(turn_id=3, role="assistant", tool_calls=[c_unrel]),
            Turn(turn_id=4, role="tool", content=unrel_content, receipts=[r_unrel]),
        ]
    )

    # 3 intermediate transactions so turns 1..4 fall outside keep_recent_transactions=2
    for s in range(3):
        cid = f"c_mid_{s}"
        tc = ToolCall(cid, "bash", {"command": f"echo step_{s}"})
        rc = ToolReceipt(cid, "bash", "ok " * 60, exit_code=0)
        turns.append(Turn(turn_id=len(turns), role="assistant", tool_calls=[tc]))
        turns.append(Turn(turn_id=len(turns), role="tool", content=rc.output, receipts=[rc]))

    # Final transaction edits src/target.py
    c_ed = ToolCall(
        "c_ed",
        "edit_file",
        {"path": "./src/target.py", "old_str": "return 0", "new_str": "return 1"},
    )
    r_ed = ToolReceipt(
        "c_ed",
        "edit_file",
        "patched",
        exit_code=0,
        diff="--- a/src/target.py\n+++ b/src/target.py\n@@ -1 +1 @@\n-return 0\n+return 1\n",
    )
    turns.append(Turn(turn_id=len(turns), role="assistant", tool_calls=[c_ed]))
    turns.append(Turn(turn_id=len(turns), role="tool", content="patched", receipts=[r_ed]))

    traj = Trajectory(uuid="dep_test", turns=turns)
    cfg = WindowConfig(
        window_tokens=750,
        keep_recent_transactions=1,
        fold_head_chars=80,
        fold_tail_chars=80,
    )
    windows, summary = window_trajectories([traj], cfg)
    assert len(windows) >= 2
    assert all(w.total_tokens() <= cfg.window_tokens for w in windows)
    assert summary.preserved_dep_reads_count >= 1
    assert summary.folded_receipts_count >= 1

    last_win = windows[-1]
    rc_map = last_win.receipt_map()
    # Read of edited src/target.py kept verbatim!
    assert rc_map["c_dep"].output == dep_content
    # Read of unedited src/unrelated.py folded to head + [diag] + tail!
    assert "[folded" in rc_map["c_unrel"].output
    assert "[diag]" in rc_map["c_unrel"].output

    # Under an even tighter budget (650), c_dep (Tier 2) still survives while older logs evict!
    tight_cfg = WindowConfig(
        window_tokens=650,
        keep_recent_transactions=1,
        fold_head_chars=80,
        fold_tail_chars=80,
    )
    tight_wins, tight_summary = window_trajectories([traj], tight_cfg)
    assert all(w.total_tokens() <= 650 for w in tight_wins)
    assert tight_summary.preserved_dep_reads_count >= 1
    assert tight_summary.evicted_prefix_txs_count >= 1
    assert tight_wins[-1].receipt_map()["c_dep"].output == dep_content


def test_fold_output_text_short_passthrough() -> None:
    txt, folded = fold_output_text("short output", head_chars=100, tail_chars=100)
    assert txt == "short output"
    assert not folded


def test_strip_harness_boilerplate_removes_xml_tags_and_run_dirs() -> None:
    raw = (
        "<environment_context>cwd: /workspace/run_9981\n</environment_context>\n"
        "Fix bug in /tmp/run_abc12/parser.py\n"
        "<system-reminder>Do not skip tests.</system-reminder>"
    )
    cleaned = strip_harness_boilerplate(raw)
    assert "<environment_context>" not in cleaned
    assert "<system-reminder>" not in cleaned
    assert "Fix bug in <RUN_DIR>/parser.py" == cleaned


def test_indirect_instruction_md_resolution_and_component_grouping() -> None:
    spec_text = (
        "Implement topological cycle detection in src/graph/toposort.py with Kahn's algorithm."
    )
    c_a = ToolCall("ca", "read_file", {"path": "instruction.md"})
    r_a = ToolReceipt("ca", "read_file", spec_text, exit_code=0)
    t_a = Trajectory(
        uuid="rollout_a",
        turns=[
            Turn(
                turn_id=0,
                role="user",
                content=(
                    "<environment_context>id:1</environment_context>Read instruction.md and solve."
                ),
            ),
            Turn(turn_id=1, role="assistant", tool_calls=[c_a]),
            Turn(turn_id=2, role="tool", receipts=[r_a]),
            Turn(turn_id=3, role="assistant", content="Done."),
        ],
    )

    c_b = ToolCall("cb", "bash", {"command": "cat /workspace/instruction.md"})
    r_b = ToolReceipt("cb", "bash", spec_text, exit_code=0)
    t_b = Trajectory(
        uuid="rollout_b",
        turns=[
            Turn(
                turn_id=0,
                role="user",
                content=(
                    "<system-reminder>reminder</system-reminder>Complete task in instruction.md"
                ),
            ),
            Turn(turn_id=1, role="assistant", tool_calls=[c_b]),
            Turn(turn_id=2, role="tool", receipts=[r_b]),
            Turn(turn_id=3, role="assistant", content="Finished."),
        ],
    )
    assert resolve_effective_task_text(t_a) == resolve_effective_task_text(t_b)
    assert compute_effective_task_hash(t_a) == compute_effective_task_hash(t_b)

    other = Trajectory(
        uuid="distinct_task",
        turns=[
            Turn(
                turn_id=0,
                role="user",
                content="Optimize matrix transpose cache locality in linalg.py.",
            ),
            Turn(turn_id=1, role="assistant", content="Done."),
        ],
    )
    res = split_train_val([t_a, t_b, other], SplitConfig(val_ratio=0.34, seed=7))
    assert res.num_components == 2
    assert res.overlap_count == 0
    # rollout_a and rollout_b must land in the SAME split!
    train_ids = {t.uuid for t in res.train}
    val_ids = {t.uuid for t in res.val}
    assert ({"rollout_a", "rollout_b"} <= train_ids) or ({"rollout_a", "rollout_b"} <= val_ids)


@given(
    task_ids=st.lists(st.integers(min_value=0, max_value=14), min_size=1, max_size=35),
    val_ratio=st.floats(min_value=0.05, max_value=0.45),
    seed=st.integers(min_value=0, max_value=1000),
)
@settings(max_examples=50)
def test_invariant3_property_zero_train_val_task_hash_overlap(
    task_ids: list[int],
    val_ratio: float,
    seed: int,
) -> None:
    """Hard Invariant #3: Connected-component split achieves 0% Train/Val task-hash overlap."""
    trajs: list[Trajectory] = []
    for idx, tid in enumerate(task_ids):
        prompt = (
            f"<environment_context>run_{idx}</environment_context>\n"
            f"Unique engineering specification number {tid}: fix memory leak in buffer_{tid}.py "
            f"when ring capacity reaches {64 + tid * 8} elements."
        )
        trajs.append(
            Trajectory(
                uuid=f"t_{idx}",
                source_uuid=f"src_{tid if idx % 3 == 0 else idx}",
                turns=[
                    Turn(turn_id=0, role="user", content=prompt),
                    Turn(turn_id=1, role="assistant", content=f"Patched buffer_{tid}."),
                ],
            )
        )

    res = split_train_val(trajs, SplitConfig(val_ratio=val_ratio, seed=seed))
    assert len(res.train) + len(res.val) == len(trajs)
    train_eff_hashes = {compute_effective_task_hash(t) for t in res.train}
    val_eff_hashes = {compute_effective_task_hash(t) for t in res.val}
    assert (train_eff_hashes & val_eff_hashes) == set()
    assert res.overlap_count == 0


def test_window_trajectory_invalid_window_tokens_rejected() -> None:
    import pytest

    traj = _make_tx_traj("inv_win", [(1, 5, 1)])
    with pytest.raises(ValueError, match="window_tokens"):
        window_trajectory(traj, WindowConfig(window_tokens=0))


def test_window_single_oversized_atomic_transaction_never_splits_pair() -> None:
    import pytest

    traj = _make_tx_traj("oversized_tx", [(2, 120, 1), (1, 80, 1)])
    # Both transactions exceed 80 tokens unfolded (287 and 109 tokens), so tool outputs are capped
    # to <= 80 tokens while conserving 100% of assistant supervised tokens and 0 broken pairs.
    windows, _ = window_trajectories([traj], WindowConfig(window_tokens=80))
    assert len(windows) == 2
    for w in windows:
        assert w.validate() == []
        assert w.total_tokens() <= 80
    assert sum(w.supervised_tokens() for w in windows) == traj.supervised_tokens()

    # If window_tokens is smaller than a single assistant turn's irreducible tokens (47), fail fast.
    with pytest.raises(ValueError, match="irreducible atomic transaction"):
        window_trajectory(traj, WindowConfig(window_tokens=20))


def _build_long_swe_trajectory(num_transactions: int) -> Trajectory:
    """Build a realistic long-horizon SWE trajectory with reads, verbose pytests, and edits."""
    turns: list[Turn] = [
        Turn(turn_id=0, role="system", content="You are an autonomous software engineering agent."),
        Turn(
            turn_id=1,
            role="user",
            content=(
                f"Resolve multi-module state synchronization bugs across {num_transactions} "
                "debugging transactions and verify the full pytest suite passes."
            ),
        ),
    ]
    for idx in range(num_transactions):
        mod = f"src/engine/module_{idx % 8}.py"
        cid = f"swe_call_{idx}"
        if idx % 4 == 0:
            tc = ToolCall(cid, "read_file", {"path": mod})
            body = "\n".join(f"def compute_{idx}_{ln}(val): return val + {ln}" for ln in range(36))
            rc = ToolReceipt(cid, "read_file", body, exit_code=0)
        elif idx % 4 == 2:
            target_mod = f"src/engine/module_{(idx - 2) % 8}.py"
            diff = (
                f"--- a/{target_mod}\n+++ b/{target_mod}\n@@ -1,2 +1,2 @@\n"
                "-def compute(val): return val\n+def compute(val): return val + 1\n"
            )
            tc = ToolCall(
                cid,
                "edit_file",
                {"path": target_mod, "old_str": "return val", "new_str": "return val + 1"},
            )
            rc = ToolReceipt(cid, "edit_file", "Applied 1 edit.", exit_code=0, diff=diff)
        else:
            tc = ToolCall(cid, "bash", {"command": f"pytest tests/test_mod_{idx % 8}.py -q"})
            lines = [f"tests/test_mod_{idx % 8}.py::test_case_{k} PASSED" for k in range(26)]
            if idx % 9 == 1:
                lines.insert(12, "Warning: slow fixture teardown detected in sandbox")
            rc = ToolReceipt(cid, "bash", "\n".join(lines), exit_code=0)
        turns.append(
            Turn(
                turn_id=len(turns),
                role="assistant",
                reasoning=f"Transaction {idx}: evaluating `{mod}` invariants and test feedback.",
                content=f"Executing step {idx}.",
                tool_calls=[tc],
            )
        )
        turns.append(Turn(turn_id=len(turns), role="tool", content=rc.output, receipts=[rc]))
    return Trajectory(uuid=f"swe_stress_{num_transactions}", turns=turns)


def test_long_horizon_96_and_150_tx_swe_stress_hard_budget_and_conservation() -> None:
    """P0-4 stress gate: 96-tx and 150-tx SWE trajectories never exceed window_tokens=4096."""
    cfg = WindowConfig(window_tokens=4096, keep_recent_transactions=3)

    traj_96 = _build_long_swe_trajectory(96)
    assert traj_96.total_tokens() > 18000
    wins_96, sum_96 = window_trajectories([traj_96], cfg)

    assert max(w.total_tokens() for w in wins_96) <= 4096
    # Balanced active batching (~8-12 transactions/window), never 80+ 1-tx degenerate slices!
    assert 6 <= len(wins_96) <= 16
    assert sum_96.output_supervised_tokens == traj_96.supervised_tokens()
    assert sum_96.preserved_dep_reads_count >= 1
    assert sum_96.evicted_prefix_txs_count > 0
    for w in wins_96:
        assert w.validate() == []
        assert w.supervised_tokens() >= 200

    traj_150 = _build_long_swe_trajectory(150)
    assert traj_150.total_tokens() > 28000
    wins_150, sum_150 = window_trajectories([traj_150], cfg)
    assert max(w.total_tokens() for w in wins_150) <= 4096
    assert 10 <= len(wins_150) <= 24
    assert sum_150.output_supervised_tokens == traj_150.supervised_tokens()
    assert all(w.validate() == [] for w in wins_150)


@given(
    pinned_words=st.integers(min_value=4, max_value=140),
    tx_kinds=st.lists(
        st.tuples(
            st.sampled_from(["read", "edit", "bash", "summary"]),
            st.integers(min_value=0, max_value=3),
            st.integers(min_value=3, max_value=220),
            st.booleans(),
        ),
        min_size=2,
        max_size=16,
    ),
    extra_budget=st.integers(min_value=0, max_value=350),
    keep_recent=st.integers(min_value=0, max_value=4),
)
@settings(max_examples=60)
def test_property_hard_prefix_budget_across_diverse_swe_transactions(
    pinned_words: int,
    tx_kinds: list[tuple[str, int, int, bool]],
    extra_budget: int,
    keep_recent: int,
) -> None:
    """Property test simultaneously asserting <= window_tokens, 0 broken pairs, 100% sup tokens."""
    turns: list[Turn] = [
        Turn(0, "system", content="System rules."),
        Turn(1, "user", content=" ".join(f"p{i}" for i in range(pinned_words))),
    ]
    for idx, (kind, mod_id, out_words, add_user_note) in enumerate(tx_kinds):
        if add_user_note:
            turns.append(Turn(len(turns), "user", content=f"Follow-up hint {idx} " * 6))
        mod = f"src/mod_{mod_id}.py"
        cid = f" prop_c_{idx}".strip()
        if kind == "summary":
            turns.append(Turn(len(turns), "assistant", reasoning=f"r{idx}", content=f"done {idx}"))
            continue
        if kind == "read":
            tc = ToolCall(cid, "read_file", {"path": mod})
            out = " ".join(f"line_{w}" for w in range(out_words))
            rc = ToolReceipt(cid, "read_file", out, exit_code=0)
        elif kind == "edit":
            tc = ToolCall(cid, "edit_file", {"path": mod, "old_str": "a", "new_str": "b"})
            out = " ".join(f" patched_{w}" for w in range(min(out_words, 30)))
            rc = ToolReceipt(
                cid, "edit_file", out, exit_code=0, diff=f"--- a/{mod}\n+++ b/{mod}\n"
            )
        else:
            tc = ToolCall(cid, "bash", {"command": "pytest -q"})
            out = " ".join(f"log_{w}" for w in range(out_words))
            rc = ToolReceipt(cid, "bash", out, exit_code=0)
        turns.append(
            Turn(len(turns), "assistant", reasoning=f"t{idx}", content=f"a{idx}", tool_calls=[tc])
        )
        turns.append(Turn(len(turns), "tool", content=rc.output, receipts=[rc]))

    traj = Trajectory(uuid="diverse_prop", turns=turns)
    _, txs = group_atomic_transactions(traj)
    min_floor = max(
        sum(t.token_count() for t in tx.turns if t.role == "assistant")
        + 3 * sum(1 for t in tx.turns if t.role == "tool")
        for tx in txs
    )
    window_tokens = max(3, min_floor) + extra_budget
    cfg = WindowConfig(
        window_tokens=window_tokens,
        keep_recent_transactions=keep_recent,
        fold_head_chars=40,
        fold_tail_chars=40,
    )
    wins, summary = window_trajectories([traj], cfg)
    assert all(w.total_tokens() <= cfg.window_tokens for w in wins)
    assert all(w.validate() == [] for w in wins)
    assert sum(w.supervised_tokens() for w in wins) == traj.supervised_tokens()
    assert summary.output_supervised_tokens == traj.supervised_tokens()


def test_window_huge_single_tool_receipt_and_pinned_only_edge_cases() -> None:
    import pytest

    # 1. Invalid max_prefix_fraction rejected
    t_simple = _make_tx_traj("simple", [(1, 5, 1)])
    with pytest.raises(ValueError, match="max_prefix_fraction"):
        window_trajectory(t_simple, WindowConfig(window_tokens=200, max_prefix_fraction=1.0))

    # 2. Pinned-only trajectory exceeding window_tokens is deterministically trimmed to budget
    pinned_only = Trajectory(
        uuid="pinned_only",
        turns=[
            Turn(0, "system", content="system " * 50),
            Turn(1, "user", content="user " * 80),
        ],
    )
    with pytest.raises(ValueError, match="3-token ChatML"):
        window_trajectory(pinned_only, WindowConfig(window_tokens=2))
    p_wins, _, _ = window_trajectory(pinned_only, WindowConfig(window_tokens=40))
    assert len(p_wins) == 1
    assert p_wins[0].total_tokens() <= 40
    assert p_wins[0].supervised_tokens() == 0

    # 3. Single active tx with 9,000-token tool output under window_tokens=4096 keeps pinned prompt
    huge_out = "\n".join(f"stdout log line {i}: status=OK payload={'x' * 40}" for i in range(900))
    tc = ToolCall("c_huge", "bash", {"command": "pytest -vv"})
    rc = ToolReceipt("c_huge", "bash", huge_out, exit_code=0)
    huge_traj = Trajectory(
        uuid="huge_single_tool",
        turns=[
            Turn(0, "system", content="You are a careful SWE agent."),
            Turn(1, "user", content="Run verbose suite and summarize."),
            Turn(2, "assistant", reasoning="Running pytest -vv.", content="", tool_calls=[tc]),
            Turn(3, "tool", content=huge_out, receipts=[rc]),
            Turn(4, "assistant", reasoning="All green.", content="Suite passed."),
        ],
    )
    assert huge_traj.total_tokens() > 9000
    h_wins, h_sum = window_trajectories([huge_traj], WindowConfig(window_tokens=4096))
    assert all(w.total_tokens() <= 4096 for w in h_wins)
    assert all(w.validate() == [] for w in h_wins)
    assert h_sum.output_supervised_tokens == huge_traj.supervised_tokens()
    assert any(t.role == "user" and "Run verbose suite" in t.content for t in h_wins[0].turns)


def test_split_train_val_invalid_ratio_and_empty_input() -> None:
    import pytest

    empty_res = split_train_val([], SplitConfig(val_ratio=0.1))
    assert empty_res.train == [] and empty_res.val == []

    t = Trajectory(uuid="one", turns=[Turn(turn_id=0, role="user", content="x")])
    zero_val = split_train_val([t], SplitConfig(val_ratio=0.0))
    assert len(zero_val.train) == 1 and len(zero_val.val) == 0

    with pytest.raises(ValueError, match="val_ratio"):
        split_train_val([t], SplitConfig(val_ratio=1.0))


def test_split_jaccard_near_duplicate_tasks_merged_into_same_component() -> None:
    shared = (
        "implement deterministic BPE merge priority queue tie breaking in tokenizer module "
        "so identical frequency pairs merge in lexicographical byte order across shards"
    )
    t1 = Trajectory(
        uuid="nd_1",
        turns=[Turn(turn_id=0, role="user", content=shared + " version alpha")],
    )
    t2 = Trajectory(
        uuid="nd_2",
        turns=[Turn(turn_id=0, role="user", content=shared + " version beta")],
    )
    t3 = Trajectory(
        uuid="unrelated_3",
        turns=[Turn(turn_id=0, role="user", content="Fix UDP socket timeout backoff in dns.py")],
    )
    res = split_train_val(
        [t1, t2, t3], SplitConfig(val_ratio=0.35, ngram_size=5, jaccard_threshold=0.6)
    )
    assert res.num_components == 2
    assert res.overlap_count == 0
