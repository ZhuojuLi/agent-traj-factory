"""Trajectory schemas, deterministic tokenization, validation, and ChatML 3-field serialization."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_TOKEN_RE = re.compile(r"<\|[^|>\s]+\|>|</?[a-zA-Z0-9_-]+>|\w+|[^\w\s]")
_THINK_EXTRACT_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def tokenize_text(text: str) -> list[str]:
    """Deterministic lightweight tokenizer aligned with ChatML structural delimiters."""
    if not text:
        return []
    return _TOKEN_RE.findall(text)


@dataclass(slots=True)
class ToolCall:
    """Single structured tool invocation emitted by an assistant turn."""

    call_id: str
    name: str
    arguments: dict[str, Any] | str = field(default_factory=dict)

    def arguments_dict(self) -> dict[str, Any]:
        """Return arguments parsed as a dictionary when valid JSON, else wrapped raw string."""
        if isinstance(self.arguments, dict):
            return dict(self.arguments)
        try:
            parsed = json.loads(self.arguments)
            if isinstance(parsed, dict):
                return parsed
            return {"_value": parsed}
        except json.JSONDecodeError:
            return {"_raw": self.arguments}

    def arguments_json(self) -> str:
        """Return canonical JSON string representation of arguments."""
        if isinstance(self.arguments, str):
            return self.arguments
        return json.dumps(self.arguments, ensure_ascii=False, sort_keys=True)

    def to_chatml(self) -> dict[str, Any]:
        """Serialize into OpenAI/ChatML function tool_call structure."""
        return {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json(),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": self.arguments,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        if "function" in data and isinstance(data["function"], Mapping):
            fn = data["function"]
            return cls(
                call_id=str(data.get("id") or data.get("call_id") or ""),
                name=str(fn.get("name") or ""),
                arguments=fn.get("arguments", {}),
            )
        return cls(
            call_id=str(data.get("call_id") or data.get("id") or ""),
            name=str(data.get("name") or ""),
            arguments=data.get("arguments", {}),
        )


@dataclass(slots=True)
class ToolReceipt:
    """Execution observation paired to a ToolCall by call_id."""

    call_id: str
    name: str
    output: str
    exit_code: int | None = None
    diff: str | None = None
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "call_id": self.call_id,
            "name": self.name,
            "output": self.output,
        }
        if self.exit_code is not None:
            out["exit_code"] = self.exit_code
        if self.diff is not None:
            out["diff"] = self.diff
        if self.duration_ms is not None:
            out["duration_ms"] = self.duration_ms
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolReceipt:
        exit_raw = data.get("exit_code")
        dur_raw = data.get("duration_ms")
        return cls(
            call_id=str(data.get("call_id") or data.get("tool_call_id") or ""),
            name=str(data.get("name") or ""),
            output=str(data.get("output") if "output" in data else data.get("content", "")),
            exit_code=int(exit_raw) if exit_raw is not None else None,
            diff=str(data["diff"]) if data.get("diff") is not None else None,
            duration_ms=int(dur_raw) if dur_raw is not None else None,
        )


@dataclass(slots=True)
class Turn:
    """Single message or assistant step in a multi-turn trajectory."""

    turn_id: int
    role: str
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    receipts: list[ToolReceipt] = field(default_factory=list)
    loss_mask: int | None = None
    source_turn_id: int | None = None
    token_nlls: list[float] | None = None

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Invalid role {self.role!r}; expected one of {sorted(VALID_ROLES)}")
        if self.loss_mask is None:
            self.loss_mask = 1 if self.role == "assistant" else 0
        if self.role != "assistant":
            self.loss_mask = 0
        if self.loss_mask not in (0, 1):
            raise ValueError(f"loss_mask must be 0 or 1, got {self.loss_mask!r}")
        if self.source_turn_id is None:
            self.source_turn_id = self.turn_id

    def render_chatml_text(self) -> str:
        """Render turn as canonical ChatML text used for consistent token accounting."""
        parts = [f"<|im_start|>{self.role}\n"]
        if self.role == "assistant" and self.reasoning:
            parts.append(f"<think>{self.reasoning}</think>\n")
        if self.content:
            parts.append(self.content)
        elif self.role == "tool" and self.receipts:
            parts.append(self.receipts[0].output)
        for tc in self.tool_calls:
            parts.append(f"\n<tool_call>{tc.name}({tc.arguments_json()})</tool_call>")
        parts.append("<|im_end|>\n")
        return "".join(parts)

    def tokens(self) -> list[str]:
        """Return deterministic token sequence for this turn."""
        return tokenize_text(self.render_chatml_text())

    def token_count(self) -> int:
        """Return exact deterministic token count for this turn."""
        return len(self.tokens())

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "loss_mask": self.loss_mask,
            "source_turn_id": self.source_turn_id,
        }
        if self.reasoning:
            out["reasoning"] = self.reasoning
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.receipts:
            out["receipts"] = [rc.to_dict() for rc in self.receipts]
        if self.token_nlls is not None:
            out["token_nlls"] = list(self.token_nlls)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_turn_id: int = 0) -> Turn:
        tcs = [ToolCall.from_dict(x) for x in data.get("tool_calls", [])]
        rcs = [ToolReceipt.from_dict(x) for x in data.get("receipts", [])]
        role = str(data["role"])
        if role == "tool" and not rcs and ("tool_call_id" in data or "call_id" in data):
            rcs = [ToolReceipt.from_dict(data)]
        nlls_raw = data.get("token_nlls")
        nlls = [float(v) for v in nlls_raw] if nlls_raw is not None else None
        lm_raw = data.get("loss_mask")
        return cls(
            turn_id=int(data.get("turn_id", default_turn_id)),
            role=role,
            content=str(data.get("content") or ""),
            reasoning=str(data.get("reasoning") or data.get("reasoning_content") or ""),
            tool_calls=tcs,
            receipts=rcs,
            loss_mask=int(lm_raw) if lm_raw is not None else None,
            source_turn_id=(
                int(data["source_turn_id"]) if data.get("source_turn_id") is not None else None
            ),
            token_nlls=nlls,
        )


@dataclass(slots=True)
class Trajectory:
    """Multi-turn agent trajectory with validation and strict 3-field SFT export."""

    uuid: str
    turns: list[Turn]
    tools: list[dict[str, Any]] = field(default_factory=list)
    source_uuid: str | None = None
    window_index: int = 0
    is_split: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.uuid or not self.uuid.strip():
            raise ValueError("Trajectory.uuid must be a non-empty string")
        if self.source_uuid is None:
            self.source_uuid = self.uuid

    def validate(self) -> list[str]:
        """Return list of structural validation errors (empty list means valid)."""
        errors: list[str] = []
        if not self.turns:
            errors.append("Trajectory has zero turns")
            return errors
        seen_calls: set[str] = set()
        seen_receipts: set[str] = set()
        for idx, turn in enumerate(self.turns):
            if turn.role not in VALID_ROLES:
                errors.append(f"Turn {idx} has invalid role {turn.role!r}")
            for tc in turn.tool_calls:
                if not tc.call_id:
                    errors.append(f"Turn {idx} has ToolCall with empty call_id")
                elif tc.call_id in seen_calls:
                    errors.append(f"Duplicate ToolCall call_id {tc.call_id!r} at turn {idx}")
                seen_calls.add(tc.call_id)
            for rc in turn.receipts:
                if not rc.call_id:
                    errors.append(f"Turn {idx} has ToolReceipt with empty call_id")
                elif rc.call_id not in seen_calls:
                    errors.append(f"Orphan ToolReceipt {rc.call_id!r} at turn {idx}")
                if rc.call_id in seen_receipts:
                    errors.append(f"Duplicate ToolReceipt {rc.call_id!r} at turn {idx}")
                seen_receipts.add(rc.call_id)
            if turn.token_nlls is not None and len(turn.token_nlls) != turn.token_count():
                errors.append(
                    f"Turn {idx} token_nlls length {len(turn.token_nlls)} != {turn.token_count()}"
                )
        missing = seen_calls - seen_receipts
        if missing:
            errors.append(f"Unmatched ToolCall IDs missing ToolReceipt: {sorted(missing)}")
        return errors

    def assert_valid(self) -> None:
        """Raise ValueError if any structural invariant is violated."""
        errs = self.validate()
        if errs:
            raise ValueError(f"Invalid Trajectory {self.uuid!r}: " + "; ".join(errs))

    def total_tokens(self) -> int:
        return sum(t.token_count() for t in self.turns)

    def supervised_tokens(self) -> int:
        return sum(
            t.token_count() for t in self.turns if t.role == "assistant" and t.loss_mask == 1
        )

    def assistant_steps(self) -> int:
        return sum(1 for t in self.turns if t.role == "assistant")

    def receipt_map(self) -> dict[str, ToolReceipt]:
        """Map call_id -> ToolReceipt across all turns."""
        out: dict[str, ToolReceipt] = {}
        for turn in self.turns:
            for rc in turn.receipts:
                out[rc.call_id] = rc
        return out

    def call_map(self) -> dict[str, ToolCall]:
        """Map call_id -> ToolCall across all turns."""
        out: dict[str, ToolCall] = {}
        for turn in self.turns:
            for tc in turn.tool_calls:
                out[tc.call_id] = tc
        return out

    def to_chatml_messages(self) -> list[dict[str, Any]]:
        """Convert turns into clean ChatML message dictionaries."""
        messages: list[dict[str, Any]] = []
        emitted_tool_ids: set[str] = {
            t.receipts[0].call_id for t in self.turns if t.role == "tool" and t.receipts
        }
        for turn in self.turns:
            if turn.role == "tool":
                rc = turn.receipts[0] if turn.receipts else None
                msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": rc.call_id if rc else "",
                    "name": rc.name if rc else "",
                    "content": turn.content if turn.content else (rc.output if rc else ""),
                }
                messages.append(msg)
                continue
            content = turn.content
            if turn.role == "assistant" and turn.reasoning:
                content = (
                    f"<think>{turn.reasoning}</think>\n{content}"
                    if content
                    else f"<think>{turn.reasoning}</think>"
                )
            msg = {"role": turn.role, "content": content}
            if turn.tool_calls:
                msg["tool_calls"] = [tc.to_chatml() for tc in turn.tool_calls]
            messages.append(msg)
            if turn.role == "assistant" and turn.receipts:
                for rc in turn.receipts:
                    if rc.call_id not in emitted_tool_ids:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": rc.call_id,
                                "name": rc.name,
                                "content": rc.output,
                            }
                        )
        return messages

    def to_sft_row(self) -> dict[str, Any]:
        """Export strict 3-field training row: {'uuid', 'messages', 'tools'}."""
        return {
            "uuid": self.uuid,
            "messages": self.to_chatml_messages(),
            "tools": list(self.tools),
        }

    def sft_row_sha256(self) -> str:
        """Compute canonical SHA-256 digest of the strict 3-field SFT row."""
        canonical = json.dumps(self.to_sft_row(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "source_uuid": self.source_uuid,
            "window_index": self.window_index,
            "is_split": self.is_split,
            "turns": [t.to_dict() for t in self.turns],
            "tools": list(self.tools),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trajectory:
        if "turns" in data:
            turns = [Turn.from_dict(t, i) for i, t in enumerate(data["turns"])]
            return cls(
                uuid=str(data["uuid"]),
                turns=turns,
                tools=list(data.get("tools", [])),
                source_uuid=(
                    str(data["source_uuid"]) if data.get("source_uuid") is not None else None
                ),
                window_index=int(data.get("window_index", 0)),
                is_split=bool(data.get("is_split", False)),
                metadata=dict(data.get("metadata", {})),
            )
        if "messages" in data:
            return cls.from_chatml(data)
        raise ValueError("Input mapping must contain either 'turns' or 'messages'")

    @classmethod
    def from_chatml(cls, row: Mapping[str, Any]) -> Trajectory:
        """Parse a 3-field ChatML row {'uuid', 'messages', 'tools'} into a Trajectory."""
        turns: list[Turn] = []
        for idx, msg in enumerate(row.get("messages", [])):
            role = str(msg["role"])
            raw_content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            content = raw_content
            if role == "assistant" and not reasoning:
                m = _THINK_EXTRACT_RE.match(raw_content)
                if m:
                    reasoning, content = m.group(1), m.group(2)
            tcs = [ToolCall.from_dict(tc) for tc in msg.get("tool_calls", [])]
            rcs: list[ToolReceipt] = []
            if role == "tool":
                rcs = [
                    ToolReceipt(
                        call_id=str(msg.get("tool_call_id") or ""),
                        name=str(msg.get("name") or ""),
                        output=raw_content,
                    )
                ]
            turns.append(
                Turn(
                    turn_id=idx,
                    role=role,
                    content=content,
                    reasoning=reasoning,
                    tool_calls=tcs,
                    receipts=rcs,
                )
            )
        return cls(
            uuid=str(row["uuid"]),
            turns=turns,
            tools=list(row.get("tools", [])),
        )


def iter_trajectories_jsonl(path: str | Path) -> Iterator[Trajectory]:
    """Stream Trajectory objects from a JSONL file (supports rich or 3-field ChatML rows)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                yield Trajectory.from_dict(json.loads(stripped))


def read_trajectories_jsonl(path: str | Path) -> list[Trajectory]:
    """Read all Trajectory objects from a JSONL file."""
    return list(iter_trajectories_jsonl(path))


def write_trajectories_jsonl(trajectories: Iterable[Trajectory], path: str | Path) -> int:
    """Write rich Trajectory dicts to JSONL and return row count."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def write_sft_jsonl(trajectories: Iterable[Trajectory], path: str | Path) -> int:
    """Write strict 3-field {'uuid', 'messages', 'tools'} SFT rows to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj.to_sft_row(), ensure_ascii=False) + "\n")
            count += 1
    return count
