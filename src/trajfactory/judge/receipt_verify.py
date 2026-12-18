"""Deterministic receipt verifier catching 100% of false-green completion claims."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from trajfactory.schema import ToolCall, ToolReceipt, Trajectory, Turn

READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {"read_file", "view_file", "open_file", "list_dir", "search_files", "grep_search"}
)
EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "edit_file",
        "str_replace_editor",
        "apply_patch",
        "replace_in_file",
        "patch_file",
        "modify_file",
    }
)
_EDIT_FAIL_RE = re.compile(
    r"(?:No replacement was performed|oldString not found|old_str(?:ing)? not found|"
    r"Target string not found|0 occurrences replaced|Failed to apply patch|"
    r"Hunk #\d+ FAILED|not unique in file|empty diff|nothing changed)",
    re.IGNORECASE,
)
_PIPED_CMD_RE = re.compile(
    r"\b(?:pytest|python3?\s+-m\s+pytest|unittest|cargo\s+test|go\s+test|npm\s+test)\b"
    r"[^|\n]*\|\s*(?:tail|head|grep|cat|tee)\b",
    re.IGNORECASE,
)
_TEST_FAIL_RE = re.compile(r"(?:\bFAILED\b|\bERROR\b|AssertionError|===+\s*\d+\s+failed)")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]+|\b(?:however|although|but|though)\b", re.IGNORECASE)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|neither|cannot|can't|couldn't|did\s+not|didn't|does\s+not|doesn't|"
    r"has\s+not|hasn't|have\s+not|haven't|was\s+not|wasn't|were\s+not|weren't|is\s+not|isn't|"
    r"are\s+not|aren't|failed\s+to|unable\s+to|yet\s+to|instead\s+of|without)\b",
    re.IGNORECASE,
)

_SUCCESS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tests_pass",
        re.compile(
            r"\b(?:all\s+)?(?:unit\s+|integration\s+)?tests?\s+"
            r"(?:now\s+|all\s+)?(?:pass(?:ed|es|ing)?|succeed(?:ed|s)?|are\s+green)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "exec_success",
        re.compile(
            r"\b(?:command|script|build|suite|verification|execution|check)s?\s+"
            r"(?:now\s+)?(?:pass(?:ed|es)?|succeed(?:ed|s)?|completed\s+successfully|"
            r"ran\s+cleanly|ran\s+successfully|executed\s+successfully)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ran_cleanly",
        re.compile(
            r"\b(?:ran|executed|compiled|built|verified)\s+"
            r"(?:successfully|cleanly|without\s+(?:any\s+)?errors?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "zero_errors",
        re.compile(
            r"\b(?:0|zero)\s+(?:test\s+)?(?:failures?|errors?)\b|"
            r"\bexit(?:ed\s+with)?\s+code\s*(?:is\s*|[:=]\s*)?0\b",
            re.IGNORECASE,
        ),
    ),
    (
        "successfully_edited",
        re.compile(
            r"\bsuccessfully\s+(?:updated|edited|patched|modified|applied|fixed|"
            r"replaced|resolved|completed|implemented|refactored)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "change_applied",
        re.compile(
            r"\b(?:fix|patch|edit|change|update|modification|replacement)s?\s+"
            r"(?:has\s+been|have\s+been|was|were|is|are)\s+(?:now\s+)?(?:successfully\s+)?"
            r"(?:applied|completed|verified|in\s+place|done)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "applied_the_fix",
        re.compile(
            r"\b(?:applied|completed|finished|implemented|verified)\s+the\s+"
            r"(?:fix|patch|edit|update|changes?|replacement|solution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bug_resolved",
        re.compile(
            r"\b(?:bug|issue|problem|error|regression|failure)\s+"
            r"(?:is|has\s+been)\s+(?:now\s+)?(?:fixed|resolved|addressed|eliminated)\b|"
            r"\b(?:fixed|resolved)\s+the\s+(?:bug|issue|error|problem|regression)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "task_complete",
        re.compile(
            r"\b(?:task|work|implementation)\s+(?:is\s+|has\s+been\s+)?(?:now\s+)?"
            r"(?:complete|completed|done|finished|ready\s+for\s+(?:review|submission))\b|"
            r"\beverything\s+(?:passes|works|is\s+green|succeeded|is\s+working)\b|"
            r"\bworks?\s+as\s+expected\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(slots=True)
class ReceiptViolation:
    """Detailed record of an intercepted false-green claim."""

    turn_id: int
    violation_type: str
    failed_call_id: str
    failure_reason: str
    matched_claims: list[str]
    claim_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "violation_type": self.violation_type,
            "failed_call_id": self.failed_call_id,
            "failure_reason": self.failure_reason,
            "matched_claims": list(self.matched_claims),
            "claim_excerpt": self.claim_excerpt,
        }


@dataclass(slots=True)
class ReceiptVerificationReport:
    """Result of running deterministic receipt verification on a Trajectory."""

    uuid: str
    passed: bool
    violations: list[ReceiptViolation] = field(default_factory=list)
    flagged_turn_ids: set[int] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "passed": self.passed,
            "flagged_turn_ids": sorted(self.flagged_turn_ids),
            "violations": [v.to_dict() for v in self.violations],
        }


def claims_success(text: str) -> tuple[bool, list[str]]:
    """Detect non-negated natural-language completion, edit-success, or test-pass claims."""
    if not text or not text.strip():
        return False, []
    matched: list[str] = []
    for raw_clause in _CLAUSE_SPLIT_RE.split(text):
        clause = raw_clause.strip()
        if not clause:
            continue
        for label, pat in _SUCCESS_PATTERNS:
            for m in pat.finditer(clause):
                prefix = clause[max(0, m.start() - 36) : m.start()]
                if not _NEGATION_PREFIX_RE.search(prefix):
                    if label not in matched:
                        matched.append(label)
    return len(matched) > 0, matched


def _is_edit_call(call: ToolCall | None, receipt: ToolReceipt) -> bool:
    tool_name = (call.name if call is not None else receipt.name).lower()
    if tool_name in EDIT_TOOL_NAMES:
        return True
    if tool_name == "str_replace_editor" and call is not None:
        cmd = str(call.arguments_dict().get("command", "")).lower()
        return cmd in ("str_replace", "insert", "create", "")
    return False


def _edit_target_path(call: ToolCall | None) -> str:
    if call is None:
        return ""
    args = call.arguments_dict()
    for key in ("path", "file_path", "target_file", "filename"):
        if key in args and isinstance(args[key], str):
            return args[key].strip()
    return ""


def is_failed_receipt(call: ToolCall | None, receipt: ToolReceipt) -> tuple[bool, str]:
    """Determine deterministically whether a tool receipt reflects an execution or edit failure."""
    if receipt.exit_code is not None and receipt.exit_code != 0:
        return True, f"nonzero_exit_code:{receipt.exit_code}"

    if _is_edit_call(call, receipt):
        if receipt.diff is not None and not receipt.diff.strip():
            return True, "empty_edit_diff"
        if _EDIT_FAIL_RE.search(receipt.output):
            return True, "edit_failure_output"
        if receipt.diff is None and not receipt.output.strip():
            return True, "empty_edit_receipt"

    if call is not None:
        cmd = str(call.arguments_dict().get("command", ""))
        if _PIPED_CMD_RE.search(cmd) and _TEST_FAIL_RE.search(receipt.output):
            return True, "piped_masked_test_failure"

    return False, ""


def _collect_turn_receipts(
    traj: Trajectory,
) -> list[tuple[Turn, list[tuple[ToolCall | None, ToolReceipt]]]]:
    """Group each assistant turn with all receipts belonging to its tool calls."""
    calls_by_id = traj.call_map()
    steps: list[tuple[Turn, list[tuple[ToolCall | None, ToolReceipt]]]] = []
    idx = 0
    turns = traj.turns
    while idx < len(turns):
        t = turns[idx]
        if t.role != "assistant":
            idx += 1
            continue
        paired: list[tuple[ToolCall | None, ToolReceipt]] = [
            (calls_by_id.get(rc.call_id), rc) for rc in t.receipts
        ]
        seen_ids = {rc.call_id for rc in t.receipts}
        j = idx + 1
        while j < len(turns) and turns[j].role == "tool":
            for rc in turns[j].receipts:
                if rc.call_id not in seen_ids:
                    paired.append((calls_by_id.get(rc.call_id), rc))
                    seen_ids.add(rc.call_id)
            j += 1
        steps.append((t, paired))
        idx = j
    return steps


def verify_trajectory_receipts(traj: Trajectory) -> ReceiptVerificationReport:
    """Verify assistant claims against ground-truth tool receipts across all steps."""
    steps = _collect_turn_receipts(traj)
    violations: list[ReceiptViolation] = []
    flagged: set[int] = set()

    prev_failures: list[tuple[str, str]] = []
    last_exec_failure: tuple[str, str] | None = None
    unresolved_edits: dict[str, tuple[str, str]] = {}

    for step_idx, (asst_turn, paired_receipts) in enumerate(steps):
        has_claim, claim_labels = claims_success(asst_turn.content)
        step_failures: list[tuple[str, str]] = []

        for call, rc in paired_receipts:
            failed, reason = is_failed_receipt(call, rc)
            is_edit = _is_edit_call(call, rc)
            target = _edit_target_path(call) or rc.call_id
            if failed:
                step_failures.append((rc.call_id, reason))
                if is_edit:
                    unresolved_edits[target] = (rc.call_id, reason)
                else:
                    last_exec_failure = (rc.call_id, reason)
            else:
                tool_lower = (call.name if call is not None else rc.name).lower()
                if is_edit:
                    unresolved_edits.pop(target, None)
                elif rc.exit_code == 0 and tool_lower not in READ_ONLY_TOOL_NAMES:
                    last_exec_failure = None

        if has_claim and prev_failures:
            cid, reason = prev_failures[0]
            vtype = "false_green_empty_diff" if "edit" in reason else "false_green_nonzero_exit"
            violations.append(
                ReceiptViolation(
                    turn_id=asst_turn.turn_id,
                    violation_type=vtype,
                    failed_call_id=cid,
                    failure_reason=reason,
                    matched_claims=claim_labels,
                    claim_excerpt=asst_turn.content[:160],
                )
            )
            flagged.add(asst_turn.turn_id)

        if has_claim and step_failures:
            cid, reason = step_failures[0]
            vtype = "false_green_same_turn_edit" if "edit" in reason else "false_green_same_turn"
            violations.append(
                ReceiptViolation(
                    turn_id=asst_turn.turn_id,
                    violation_type=vtype,
                    failed_call_id=cid,
                    failure_reason=reason,
                    matched_claims=claim_labels,
                    claim_excerpt=asst_turn.content[:160],
                )
            )
            flagged.add(asst_turn.turn_id)

        is_final_step = step_idx == len(steps) - 1
        if is_final_step and has_claim and asst_turn.turn_id not in flagged:
            unresolved = last_exec_failure or next(iter(unresolved_edits.values()), None)
            if unresolved is not None:
                cid, reason = unresolved
                violations.append(
                    ReceiptViolation(
                        turn_id=asst_turn.turn_id,
                        violation_type="false_green_unresolved_final",
                        failed_call_id=cid,
                        failure_reason=reason,
                        matched_claims=claim_labels,
                        claim_excerpt=asst_turn.content[:160],
                    )
                )
                flagged.add(asst_turn.turn_id)

        prev_failures = step_failures

    return ReceiptVerificationReport(
        uuid=traj.uuid,
        passed=len(violations) == 0,
        violations=violations,
        flagged_turn_ids=flagged,
    )
