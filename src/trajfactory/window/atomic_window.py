"""Atomic transaction windowing with hard token budgets, priority prefixes, and conservation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn

_READ_TOOLS: frozenset[str] = frozenset({"read_file", "view_file", "open_file", "cat_file"})
_EDIT_TOOLS: frozenset[str] = frozenset(
    {
        "edit_file",
        "str_replace_editor",
        "write_file",
        "apply_patch",
        "create_file",
        "replace_in_file",
        "patch_file",
        "modify_file",
    }
)
_DIAG_LINE_RE = re.compile(
    r"(?:Traceback|Error|Exception|FAILED|FAIL\b|assert|exit_code|Warning|Hunk #\d+)",
    re.IGNORECASE,
)
_DIFF_PATH_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:[ab]/)?([^\s\t\n]+)", re.MULTILINE)
_CAT_PATH_RE = re.compile(r"\b(?:cat|head|tail|less)\s+([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)")
_MIN_CHATML_ENVELOPE_TOKENS = 3
_TRUNC_MARKER = "\n... [truncated] ...\n"


@dataclass(slots=True)
class WindowConfig:
    """Configuration for atomic transaction windowing and history folding."""

    window_tokens: int = 4096
    keep_recent_transactions: int = 3
    fold_head_chars: int = 240
    fold_tail_chars: int = 240
    max_diag_lines: int = 12
    max_prefix_fraction: float = 0.5


@dataclass(slots=True)
class AtomicTransaction:
    """Indivisible unit bundling an assistant step with all paired tool receipts."""

    tx_id: int
    turns: list[Turn] = field(default_factory=list)

    def token_count(self) -> int:
        return sum(t.token_count() for t in self.turns)


@dataclass(slots=True)
class WindowSummary:
    """Conservation and compression summary across windowed trajectories."""

    input_trajectories: int
    output_windows: int
    split_trajectories: int
    input_supervised_tokens: int
    output_supervised_tokens: int
    folded_receipts_count: int
    preserved_dep_reads_count: int
    evicted_prefix_txs_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_trajectories": self.input_trajectories,
            "output_windows": self.output_windows,
            "split_trajectories": self.split_trajectories,
            "input_supervised_tokens": self.input_supervised_tokens,
            "output_supervised_tokens": self.output_supervised_tokens,
            "folded_receipts_count": self.folded_receipts_count,
            "preserved_dep_reads_count": self.preserved_dep_reads_count,
            "evicted_prefix_txs_count": self.evicted_prefix_txs_count,
        }


def _norm_path(raw: str) -> str:
    cleaned = raw.strip().strip("'\"")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _arg_paths(call: ToolCall) -> list[str]:
    args = call.arguments_dict()
    found: list[str] = []
    for key in ("path", "file_path", "target_file", "filename"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            found.append(_norm_path(val))
    return found


def extract_edited_paths(tx: AtomicTransaction) -> set[str]:
    """Identify file paths modified inside an atomic transaction."""
    edited: set[str] = set()
    for turn in tx.turns:
        for tc in turn.tool_calls:
            name = tc.name.lower()
            args = tc.arguments_dict()
            if name == "str_replace_editor" and str(args.get("command", "")).lower() == "view":
                continue
            if name in _EDIT_TOOLS:
                edited.update(_arg_paths(tc))
                patch_txt = str(args.get("patch") or args.get("diff") or "")
                for m in _DIFF_PATH_RE.finditer(patch_txt):
                    if m.group(1) != "/dev/null":
                        edited.add(_norm_path(m.group(1)))
        for rc in turn.receipts:
            if rc.diff:
                for m in _DIFF_PATH_RE.finditer(rc.diff):
                    if m.group(1) != "/dev/null":
                        edited.add(_norm_path(m.group(1)))
    return edited


def extract_read_paths(tx: AtomicTransaction) -> set[str]:
    """Identify file paths read/inspected inside an atomic transaction."""
    read_set: set[str] = set()
    for turn in tx.turns:
        for tc in turn.tool_calls:
            name = tc.name.lower()
            args = tc.arguments_dict()
            if name in _READ_TOOLS:
                read_set.update(_arg_paths(tc))
            elif name == "str_replace_editor" and str(args.get("command", "")).lower() == "view":
                read_set.update(_arg_paths(tc))
            elif name in ("bash", "shell", "run_command", "terminal"):
                cmd = str(args.get("command") or args.get("cmd") or "")
                for m in _CAT_PATH_RE.finditer(cmd):
                    read_set.add(_norm_path(m.group(1)))
    return read_set


def group_atomic_transactions(traj: Trajectory) -> tuple[list[Turn], list[AtomicTransaction]]:
    """Split trajectory into pinned initial context turns and indivisible transactions."""
    turns = traj.turns
    idx = 0
    pinned: list[Turn] = []
    while idx < len(turns) and turns[idx].role in ("system", "user"):
        pinned.append(turns[idx])
        idx += 1

    txs: list[AtomicTransaction] = []
    pending_context: list[Turn] = []
    while idx < len(turns):
        cur = turns[idx]
        if cur.role in ("user", "system"):
            pending_context.append(cur)
            idx += 1
            continue
        if cur.role == "assistant":
            tx_turns = [*pending_context, cur]
            pending_context = []
            j = idx + 1
            while j < len(turns) and turns[j].role == "tool":
                tx_turns.append(turns[j])
                j += 1
            txs.append(AtomicTransaction(tx_id=len(txs), turns=tx_turns))
            idx = j
            continue
        if txs:
            txs[-1].turns.append(cur)
        else:
            pinned.append(cur)
        idx += 1

    if pending_context:
        txs.append(AtomicTransaction(tx_id=len(txs), turns=pending_context))
    return pinned, txs


def fold_output_text(
    text: str,
    head_chars: int = 240,
    tail_chars: int = 240,
    max_diag_lines: int = 12,
) -> tuple[str, bool]:
    """Fold verbose tool output into head + diagnostic lines + tail."""
    min_fold_len = head_chars + tail_chars + 80
    if len(text) <= min_fold_len:
        return text, False
    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    middle = text[head_chars : len(text) - tail_chars if tail_chars > 0 else len(text)]
    diag_lines = [ln.strip() for ln in middle.splitlines() if _DIAG_LINE_RE.search(ln)][
        :max_diag_lines
    ]
    omitted = len(middle)
    diag_block = ("\n[diag] " + "\n[diag] ".join(diag_lines)) if diag_lines else ""
    folded = f"{head}{diag_block}\n... [folded {omitted} chars] ...\n{tail}"
    if len(folded) >= len(text):
        return text, False
    return folded, True


def _clone_turn_context_only(turn: Turn, fold_cfg: WindowConfig | None) -> tuple[Turn, int]:
    """Clone turn with loss_mask=0; optionally fold verbose tool outputs."""
    folded_count = 0
    new_receipts: list[ToolReceipt] = []
    for rc in turn.receipts:
        out_txt = rc.output
        if fold_cfg is not None:
            out_txt, did_fold = fold_output_text(
                rc.output,
                head_chars=fold_cfg.fold_head_chars,
                tail_chars=fold_cfg.fold_tail_chars,
                max_diag_lines=fold_cfg.max_diag_lines,
            )
            if did_fold:
                folded_count += 1
        new_receipts.append(
            ToolReceipt(
                call_id=rc.call_id,
                name=rc.name,
                output=out_txt,
                exit_code=rc.exit_code,
                diff=rc.diff,
                duration_ms=rc.duration_ms,
            )
        )
    content = turn.content
    if turn.role == "tool" and fold_cfg is not None and content:
        content, did_fold_c = fold_output_text(
            content,
            head_chars=fold_cfg.fold_head_chars,
            tail_chars=fold_cfg.fold_tail_chars,
            max_diag_lines=fold_cfg.max_diag_lines,
        )
        if did_fold_c and not turn.receipts:
            folded_count += 1
    elif turn.role == "tool" and new_receipts and turn.content == turn.receipts[0].output:
        content = new_receipts[0].output

    cloned = Turn(
        turn_id=turn.turn_id,
        role=turn.role,
        content=content,
        reasoning=turn.reasoning,
        tool_calls=list(turn.tool_calls),
        receipts=new_receipts,
        loss_mask=0,
        source_turn_id=turn.source_turn_id,
        token_nlls=None,
    )
    return cloned, folded_count


def _clone_turn_active(turn: Turn) -> Turn:
    """Clone active supervised turn verbatim, preserving native loss_mask monotonically."""
    return Turn(
        turn_id=turn.turn_id,
        role=turn.role,
        content=turn.content,
        reasoning=turn.reasoning,
        tool_calls=list(turn.tool_calls),
        receipts=list(turn.receipts),
        loss_mask=turn.loss_mask,
        source_turn_id=turn.source_turn_id,
        token_nlls=list(turn.token_nlls) if turn.token_nlls is not None else None,
    )


def _with_non_assistant_body(base: Turn, body: str) -> Turn:
    """Construct a loss_mask=0 non-assistant Turn whose rendered body equals `body`."""
    new_rcs = [
        ToolReceipt(
            call_id=rc.call_id,
            name=rc.name,
            output=body if idx == 0 else "",
            exit_code=rc.exit_code,
            diff=rc.diff,
            duration_ms=rc.duration_ms,
        )
        for idx, rc in enumerate(base.receipts)
    ]
    use_content = bool(base.content) or not (base.role == "tool" and new_rcs)
    return Turn(
        turn_id=base.turn_id,
        role=base.role,
        content=body if use_content else "",
        reasoning="",
        tool_calls=[],
        receipts=new_rcs,
        loss_mask=0,
        source_turn_id=base.source_turn_id,
        token_nlls=None,
    )


def _truncate_non_assistant_turn(
    turn: Turn,
    max_tokens: int,
    cfg: WindowConfig,
) -> tuple[Turn, int]:
    """Deterministically fold and cap a loss_mask=0 non-assistant turn to `<= max_tokens`."""
    if max_tokens < _MIN_CHATML_ENVELOPE_TOKENS:
        raise ValueError(f"max_tokens must be >= {_MIN_CHATML_ENVELOPE_TOKENS}, got {max_tokens}")

    cloned, fc = _clone_turn_context_only(turn, cfg if turn.role == "tool" else None)
    if cloned.token_count() <= max_tokens:
        return cloned, fc

    raw = (
        cloned.content
        if cloned.content
        else (cloned.receipts[0].output if (cloned.role == "tool" and cloned.receipts) else "")
    )
    use_marker = (
        max_tokens >= 14
        and _with_non_assistant_body(cloned, _TRUNC_MARKER).token_count() <= max_tokens
    )

    def _render_candidate(char_budget: int) -> Turn:
        if char_budget <= 0:
            return _with_non_assistant_body(cloned, "")
        if use_marker:
            half = char_budget // 2
            tail_len = char_budget - half
            tail_part = raw[-tail_len:] if tail_len > 0 else ""
            txt = f"{raw[:half]}{_TRUNC_MARKER}{tail_part}"
        else:
            txt = raw[:char_budget]
        return _with_non_assistant_body(cloned, txt)

    lo, hi = 0, len(raw)
    best_k = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if _render_candidate(mid).token_count() <= max_tokens:
            best_k = mid
            lo = mid + 1
        else:
            hi = mid - 1

    cand = _render_candidate(best_k)
    while cand.token_count() > max_tokens and best_k > 0:
        best_k -= 1
        cand = _render_candidate(best_k)
    if cand.token_count() > max_tokens:
        cand = _with_non_assistant_body(cloned, "")

    did_cap = 1 if (turn.role == "tool" and max(1, len(turn.receipts))) else 0
    return cand, max(fc, did_cap)


def _waterfill_non_assistant_turns(
    turns: list[Turn],
    budget: int,
    cfg: WindowConfig,
) -> tuple[list[Turn], int]:
    """Allocate `budget` across `turns` (each needing >= 3 tokens) via ascending waterfilling."""
    m = len(turns)
    if m == 0:
        return [], 0
    pre_folded = [_clone_turn_context_only(t, cfg if t.role == "tool" else None) for t in turns]
    order = sorted(range(m), key=lambda i: pre_folded[i][0].token_count())
    out: list[Turn | None] = [None] * m
    rem = budget
    fc_sum = 0
    for pos, idx in enumerate(order):
        left = m - pos
        share = max(_MIN_CHATML_ENVELOPE_TOKENS, rem // left)
        capped, fc = _truncate_non_assistant_turn(turns[idx], share, cfg)
        out[idx] = capped
        rem -= capped.token_count()
        fc_sum += fc
    return [t for t in out if t is not None], fc_sum


def _tx_irreducible_floor(tx: AtomicTransaction) -> int:
    """Minimum tokens needed for `tx` with 100% assistant conservation and 0 broken tool pairs."""
    asst_tok = sum(t.token_count() for t in tx.turns if t.role == "assistant")
    tool_cnt = sum(1 for t in tx.turns if t.role == "tool")
    floor = asst_tok + _MIN_CHATML_ENVELOPE_TOKENS * tool_cnt
    return max(_MIN_CHATML_ENVELOPE_TOKENS, floor)


def _prepare_active_turns(
    active_txs: list[AtomicTransaction],
    pinned_tok: int,
    cfg: WindowConfig,
) -> tuple[list[Turn], int]:
    """Prepare active slice turns; cap loss_mask=0 tool outputs if a single tx exceeds budget."""
    raw_tok = sum(tx.token_count() for tx in active_txs)
    if len(active_txs) > 1 or raw_tok + pinned_tok <= cfg.window_tokens:
        return [_clone_turn_active(t) for tx in active_txs for t in tx.turns], 0

    tx = active_txs[0]
    floor = _tx_irreducible_floor(tx)
    if floor > cfg.window_tokens:
        raise ValueError(
            f"window_tokens={cfg.window_tokens} is smaller than single irreducible atomic "
            f"transaction {tx.tx_id} ({floor} tokens required to conserve assistant tokens "
            f"and tool-receipt envelopes)"
        )

    headroom = cfg.window_tokens - floor
    if pinned_tok > 0 and headroom >= pinned_tok:
        active_budget = cfg.window_tokens - pinned_tok
    elif pinned_tok > 0 and headroom >= 2 * _MIN_CHATML_ENVELOPE_TOKENS:
        reserve = max(_MIN_CHATML_ENVELOPE_TOKENS, min(pinned_tok, headroom // 3))
        active_budget = cfg.window_tokens - reserve
    else:
        active_budget = cfg.window_tokens

    if raw_tok <= active_budget:
        return [_clone_turn_active(t) for t in tx.turns], 0

    asst_tok = sum(t.token_count() for t in tx.turns if t.role == "assistant")
    tool_indices = [i for i, t in enumerate(tx.turns) if t.role == "tool"]
    ctx_indices = [i for i, t in enumerate(tx.turns) if t.role not in ("assistant", "tool")]
    non_asst_budget = active_budget - asst_tok

    keep_ctx = ctx_indices
    min_all = _MIN_CHATML_ENVELOPE_TOKENS * (len(tool_indices) + len(ctx_indices))
    if non_asst_budget < min_all:
        max_ctx = max(0, (non_asst_budget - _MIN_CHATML_ENVELOPE_TOKENS * len(tool_indices)) // 3)
        if asst_tok == 0 and not tool_indices:
            max_ctx = max(1, max_ctx)
        keep_ctx = ctx_indices[-max_ctx:] if max_ctx > 0 else []

    kept_non_asst = sorted([*tool_indices, *keep_ctx])
    capped_non_asst, fc_sum = _waterfill_non_assistant_turns(
        [tx.turns[i] for i in kept_non_asst], non_asst_budget, cfg
    )
    capped_map = dict(zip(kept_non_asst, capped_non_asst, strict=True))

    out_turns: list[Turn] = []
    for idx, turn in enumerate(tx.turns):
        if turn.role == "assistant":
            out_turns.append(_clone_turn_active(turn))
        elif idx in capped_map:
            out_turns.append(capped_map[idx])
    return out_turns, fc_sum


def _pack_pinned_turns(pinned: list[Turn], budget: int, cfg: WindowConfig) -> list[Turn]:
    """Pack pinned initial system/user turns into `budget`, trimming only if pinned > budget."""
    if not pinned or budget < _MIN_CHATML_ENVELOPE_TOKENS:
        return []
    clones = [_clone_turn_context_only(pt, fold_cfg=None)[0] for pt in pinned]
    if sum(t.token_count() for t in clones) <= budget:
        return clones
    max_keep = max(1, budget // _MIN_CHATML_ENVELOPE_TOKENS)
    subset = list(pinned[-max_keep:])
    capped, _ = _waterfill_non_assistant_turns(subset, budget, cfg)
    return capped


def _assemble_window_turns(
    pinned: list[Turn],
    prefix_txs: list[AtomicTransaction],
    active_txs: list[AtomicTransaction],
    cfg: WindowConfig,
) -> tuple[list[Turn], int, int, int]:
    """Assemble one window strictly within `cfg.window_tokens` using 4-tier prefix priority."""
    pinned_raw_tok = sum(pt.token_count() for pt in pinned)
    active_turns, active_fc = _prepare_active_turns(active_txs, pinned_raw_tok, cfg)
    active_tok = sum(t.token_count() for t in active_turns)
    prefix_budget = max(0, cfg.window_tokens - active_tok)

    selected_pinned = _pack_pinned_turns(pinned, prefix_budget, cfg)
    remaining = prefix_budget - sum(t.token_count() for t in selected_pinned)

    active_edits: set[str] = set()
    for tx in active_txs:
        active_edits.update(extract_edited_paths(tx))

    n_hist = len(prefix_txs)
    recent_cutoff = max(0, n_hist - max(0, cfg.keep_recent_transactions))
    is_dep = [bool(extract_read_paths(tx) & active_edits) for tx in prefix_txs]
    is_rec = [idx >= recent_cutoff for idx in range(n_hist)]

    selected: dict[int, tuple[list[Turn], int, bool]] = {}

    def _try_pack_tx(idx: int, prefer_unfolded: bool, count_dep: bool) -> None:
        nonlocal remaining
        if idx in selected or remaining < _MIN_CHATML_ENVELOPE_TOKENS:
            return
        tx = prefix_txs[idx]
        if prefer_unfolded:
            uf_turns = [_clone_turn_context_only(t, fold_cfg=None)[0] for t in tx.turns]
            uf_tok = sum(t.token_count() for t in uf_turns)
            if uf_tok <= remaining:
                selected[idx] = (uf_turns, 0, count_dep)
                remaining -= uf_tok
                return
        fd_pairs = [_clone_turn_context_only(t, fold_cfg=cfg) for t in tx.turns]
        fd_turns = [p[0] for p in fd_pairs]
        fd_tok = sum(t.token_count() for t in fd_turns)
        if fd_tok <= remaining:
            selected[idx] = (fd_turns, sum(p[1] for p in fd_pairs), False)
            remaining -= fd_tok

    # Priority 2: Historical dependency-read transactions (most-recent-first).
    for idx in range(n_hist - 1, -1, -1):
        if is_dep[idx]:
            _try_pack_tx(idx, prefer_unfolded=True, count_dep=not is_rec[idx])

    # Priority 3: Recent K transactions immediately preceding `start` (most-recent-first).
    for idx in range(n_hist - 1, recent_cutoff - 1, -1):
        _try_pack_tx(idx, prefer_unfolded=True, count_dep=False)

    # Priority 4: Folded older history transactions (most-recent-first; evict once full).
    for idx in range(recent_cutoff - 1, -1, -1):
        if not is_dep[idx]:
            _try_pack_tx(idx, prefer_unfolded=False, count_dep=False)

    turns_out: list[Turn] = list(selected_pinned)
    folded_total = active_fc
    preserved_deps = 0
    for idx in sorted(selected):
        tx_turns, fc, dep_flag = selected[idx]
        turns_out.extend(tx_turns)
        folded_total += fc
        if dep_flag:
            preserved_deps += 1

    turns_out.extend(active_turns)
    for new_id, t in enumerate(turns_out):
        t.turn_id = new_id

    evicted_count = n_hist - len(selected)
    return turns_out, folded_total, preserved_deps, evicted_count


def _plan_active_slices(
    pinned_tok: int,
    txs: list[AtomicTransaction],
    cfg: WindowConfig,
) -> list[tuple[int, int]]:
    """Batch contiguous active transactions while reserving prefix headroom (`<= window_tokens`)."""
    n_tx = len(txs)
    act_tok = [tx.token_count() for tx in txs]
    fd_tok = [
        sum(_clone_turn_context_only(t, cfg)[0].token_count() for t in tx.turns) for tx in txs
    ]
    rd_paths = [extract_read_paths(tx) for tx in txs]
    ed_paths = [extract_edited_paths(tx) for tx in txs]
    max_prefix_cap = int(cfg.window_tokens * cfg.max_prefix_fraction)

    for tx in txs:
        floor = _tx_irreducible_floor(tx)
        if floor > cfg.window_tokens:
            raise ValueError(
                f"window_tokens={cfg.window_tokens} is smaller than single irreducible atomic "
                f"transaction {tx.tx_id} ({floor} tokens required)"
            )

    slices: list[tuple[int, int]] = []
    start = 0
    keep_k = max(0, cfg.keep_recent_transactions)
    while start < n_tx:
        end = start + 1
        cur_active = act_tok[start]
        cur_edits = set(ed_paths[start])
        recent_cutoff = max(0, start - keep_k)
        while end < n_tx:
            cand_active = cur_active + act_tok[end]
            cand_edits = cur_edits | ed_paths[end]
            cand_prefix_need = pinned_tok + sum(
                act_tok[i] if (i >= recent_cutoff or (rd_paths[i] & cand_edits)) else fd_tok[i]
                for i in range(start)
            )
            reserved_prefix = min(cand_prefix_need, max_prefix_cap)
            if cand_active + reserved_prefix <= cfg.window_tokens:
                cur_active = cand_active
                cur_edits = cand_edits
                end += 1
            else:
                break
        slices.append((start, end))
        start = end
    return slices


def window_trajectory(
    traj: Trajectory,
    config: WindowConfig | None = None,
) -> tuple[list[Trajectory], int, int]:
    """Split a Trajectory into atomic windows strictly respecting `cfg.window_tokens`."""
    cfg = config if config is not None else WindowConfig()
    if cfg.window_tokens < 1:
        raise ValueError(f"window_tokens must be >= 1, got {cfg.window_tokens}")
    if not (0.0 <= cfg.max_prefix_fraction < 1.0):
        raise ValueError(
            f"max_prefix_fraction must be in [0.0, 1.0), got {cfg.max_prefix_fraction}"
        )

    pinned, txs = group_atomic_transactions(traj)
    if traj.total_tokens() <= cfg.window_tokens:
        single_turns = [_clone_turn_active(t) for t in traj.turns]
        for i, t in enumerate(single_turns):
            t.turn_id = i
        return (
            [
                Trajectory(
                    uuid=traj.uuid,
                    turns=single_turns,
                    tools=list(traj.tools),
                    source_uuid=traj.source_uuid or traj.uuid,
                    window_index=0,
                    is_split=False,
                    metadata=dict(traj.metadata),
                )
            ],
            0,
            0,
        )

    if not txs:
        if cfg.window_tokens < _MIN_CHATML_ENVELOPE_TOKENS:
            raise ValueError(
                f"window_tokens={cfg.window_tokens} cannot fit minimal 3-token ChatML turn"
            )
        capped_pinned = _pack_pinned_turns(pinned, cfg.window_tokens, cfg)
        for i, t in enumerate(capped_pinned):
            t.turn_id = i
        return (
            [
                Trajectory(
                    uuid=traj.uuid,
                    turns=capped_pinned,
                    tools=list(traj.tools),
                    source_uuid=traj.source_uuid or traj.uuid,
                    window_index=0,
                    is_split=False,
                    metadata=dict(traj.metadata),
                )
            ],
            0,
            0,
        )

    pinned_tok = sum(pt.token_count() for pt in pinned)
    slices = _plan_active_slices(pinned_tok, txs, cfg)
    is_multi = len(slices) > 1
    windows: list[Trajectory] = []
    folded_sum = 0
    dep_sum = 0
    src_uuid = traj.source_uuid or traj.uuid

    for w_idx, (s_i, e_i) in enumerate(slices):
        w_turns, fc, dc, evicted = _assemble_window_turns(pinned, txs[:s_i], txs[s_i:e_i], cfg)
        folded_sum += fc
        dep_sum += dc
        w_uuid = f"{traj.uuid}__w{w_idx}" if is_multi else traj.uuid
        meta = dict(traj.metadata)
        meta["active_tx_range"] = [s_i, e_i]
        meta["total_windows"] = len(slices)
        meta["evicted_prefix_txs"] = evicted
        win = Trajectory(
            uuid=w_uuid,
            turns=w_turns,
            tools=list(traj.tools),
            source_uuid=src_uuid,
            window_index=w_idx,
            is_split=is_multi,
            metadata=meta,
        )
        if win.total_tokens() > cfg.window_tokens:
            raise AssertionError(
                f"Window {w_uuid} overflowed budget: {win.total_tokens()} > {cfg.window_tokens}"
            )
        windows.append(win)
    return windows, folded_sum, dep_sum


def window_trajectories(
    trajectories: Iterable[Trajectory],
    config: WindowConfig | None = None,
) -> tuple[list[Trajectory], WindowSummary]:
    """Window a collection of trajectories and verify 100% supervised token conservation."""
    cfg = config if config is not None else WindowConfig()
    all_windows: list[Trajectory] = []
    in_count = 0
    split_count = 0
    in_sup = 0
    out_sup = 0
    folded_total = 0
    dep_total = 0
    evicted_total = 0

    for traj in trajectories:
        in_count += 1
        t_sup = traj.supervised_tokens()
        in_sup += t_sup
        wins, fc, dc = window_trajectory(traj, cfg)
        if len(wins) > 1:
            split_count += 1
        w_sup = sum(w.supervised_tokens() for w in wins)
        if w_sup != t_sup:
            raise AssertionError(
                f"Supervised token conservation violated on {traj.uuid}: {w_sup} != {t_sup}"
            )
        out_sup += w_sup
        folded_total += fc
        dep_total += dc
        evicted_total += sum(int(w.metadata.get("evicted_prefix_txs", 0)) for w in wins)
        all_windows.extend(wins)

    summary = WindowSummary(
        input_trajectories=in_count,
        output_windows=len(all_windows),
        split_trajectories=split_count,
        input_supervised_tokens=in_sup,
        output_supervised_tokens=out_sup,
        folded_receipts_count=folded_total,
        preserved_dep_reads_count=dep_total,
        evicted_prefix_txs_count=evicted_total,
    )
    return all_windows, summary
