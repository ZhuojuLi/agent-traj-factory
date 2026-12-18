"""Pluggable OpenAI-compatible HTTP judge and deterministic offline MockJudge with AB/BA swap."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from trajfactory.judge.heuristics import score_trajectory_heuristics
from trajfactory.judge.receipt_verify import verify_trajectory_receipts
from trajfactory.mine.regex_miner import scan_trajectory
from trajfactory.schema import Trajectory


@dataclass(slots=True)
class JudgeVerdict:
    """Single-trajectory judge assessment."""

    uuid: str
    score: float
    passed: bool
    error_turn_ids: list[int] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "score": self.score,
            "passed": self.passed,
            "error_turn_ids": list(self.error_turn_ids),
            "rationale": self.rationale,
        }


@dataclass(slots=True)
class PairwiseResult:
    """Aggregated pairwise verdict with AB/BA position-swap & majority voting."""

    uuid_a: str
    uuid_b: str
    winner: str
    vote_counts: dict[str, int]
    position_consistent: bool
    confidence: float
    rounds: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid_a": self.uuid_a,
            "uuid_b": self.uuid_b,
            "winner": self.winner,
            "vote_counts": dict(self.vote_counts),
            "position_consistent": self.position_consistent,
            "confidence": self.confidence,
            "rounds": self.rounds,
        }


class TrajectoryJudge(Protocol):
    """Protocol implemented by both offline MockJudge and OpenAIHTTPJudge."""

    def score_single(self, traj: Trajectory) -> JudgeVerdict: ...

    def compare_ordered(self, first: Trajectory, second: Trajectory, round_idx: int = 0) -> str: ...


class MockJudge:
    """Deterministic offline judge for reproducible CI, local testing, and dry-runs."""

    def __init__(self, first_slot_bias: float = 0.0, tie_margin: float = 0.02) -> None:
        self.first_slot_bias = first_slot_bias
        self.tie_margin = tie_margin

    def score_single(self, traj: Trajectory) -> JudgeVerdict:
        rv = verify_trajectory_receipts(traj)
        hr = score_trajectory_heuristics(traj)
        hits = [h for h in scan_trajectory(traj) if not h.is_read_noise]

        err_turns: set[int] = set(rv.flagged_turn_ids) | set(hr.flagged_turn_ids)
        for h in hits:
            err_turns.add(h.turn_id)

        score = hr.score
        if not rv.passed:
            score = max(0.0, score - 0.55)
        score = max(0.0, round(score - 0.08 * len(hits), 4))
        passed = rv.passed and score >= 0.60 and not any(f.severity == "critical" for f in hr.flags)
        reasons: list[str] = []
        if not rv.passed:
            reasons.append(f"receipt_violations={len(rv.violations)}")
        if hr.flags:
            reasons.append("heuristics=" + ",".join(f.rule for f in hr.flags))
        if hits:
            reasons.append(f"active_mine_hits={len(hits)}")
        rationale = "; ".join(reasons) if reasons else "clean_verified_trajectory"
        return JudgeVerdict(
            uuid=traj.uuid,
            score=score,
            passed=passed,
            error_turn_ids=sorted(err_turns),
            rationale=rationale,
        )

    def compare_ordered(self, first: Trajectory, second: Trajectory, round_idx: int = 0) -> str:
        """Compare (first, second) in presentation order; returns 'first', 'second', or 'tie'."""
        v1 = self.score_single(first)
        v2 = self.score_single(second)
        jitter_seed = f"{first.uuid}:{second.uuid}:{round_idx}".encode()
        small_jitter = (
            int(hashlib.sha256(jitter_seed).hexdigest()[:6], 16) / 0xFFFFFF - 0.5
        ) * 1e-4
        diff = (v1.score + self.first_slot_bias + small_jitter) - v2.score
        if abs(diff) <= self.tie_margin:
            return "tie"
        return "first" if diff > 0 else "second"


class OpenAIHTTPJudge:
    """Pluggable OpenAI-compatible /v1/chat/completions HTTP judge."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        model: str = "judge-model-example",
        api_key_env: str = "TRAJFACTORY_JUDGE_API_KEY",
        timeout_s: float = 30.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    def _post_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url=f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw_content = str(body["choices"][0]["message"]["content"]).strip()
        start = raw_content.find("{")
        end = raw_content.rfind("}")
        if start != -1 and end != -1 and end >= start:
            return dict(json.loads(raw_content[start : end + 1]))
        raise ValueError("Judge response did not contain valid JSON object")

    def score_single(self, traj: Trajectory) -> JudgeVerdict:
        sys_p = (
            "You are a trajectory process judge. Return strict JSON with keys: "
            "score (0..1), passed (bool), error_turn_ids (list[int]), rationale (str)."
        )
        usr_p = json.dumps(traj.to_sft_row(), ensure_ascii=False)
        parsed = self._post_chat(sys_p, usr_p)
        return JudgeVerdict(
            uuid=traj.uuid,
            score=float(parsed.get("score", 0.0)),
            passed=bool(parsed.get("passed", False)),
            error_turn_ids=[int(x) for x in parsed.get("error_turn_ids", [])],
            rationale=str(parsed.get("rationale", "")),
        )

    def compare_ordered(self, first: Trajectory, second: Trajectory, round_idx: int = 0) -> str:
        sys_p = (
            "Compare Trajectory 1 vs Trajectory 2 on factual receipt grounding and recovery. "
            'Return strict JSON: {"winner": "first" | "second" | "tie"}.'
        )
        usr_p = json.dumps(
            {"round": round_idx, "first": first.to_sft_row(), "second": second.to_sft_row()},
            ensure_ascii=False,
        )
        parsed = self._post_chat(sys_p, usr_p)
        w = str(parsed.get("winner", "tie")).lower()
        return w if w in ("first", "second", "tie") else "tie"


def _resolve_ab_ba_pair(ab_choice: str, ba_choice: str) -> tuple[str, bool]:
    """Map (AB, BA) ordered choices back to ('A'|'B'|'tie', is_position_consistent)."""
    ab_mapped = "A" if ab_choice == "first" else ("B" if ab_choice == "second" else "tie")
    ba_mapped = "B" if ba_choice == "first" else ("A" if ba_choice == "second" else "tie")

    if ab_mapped == ba_mapped:
        return ab_mapped, True
    if ab_mapped == "tie":
        return ba_mapped, True
    if ba_mapped == "tie":
        return ab_mapped, True
    return "tie", False


def evaluate_pairwise_with_voting(
    judge: TrajectoryJudge,
    traj_a: Trajectory,
    traj_b: Trajectory,
    votes: int = 3,
    position_swap: bool = True,
) -> PairwiseResult:
    """Run majority-voted pairwise judgment with AB/BA position-swap tie-breaking."""
    if votes < 1:
        raise ValueError(f"votes must be >= 1, got {votes}")

    counts: dict[str, int] = {"A": 0, "B": 0, "tie": 0}
    consistent_rounds = 0

    for r in range(votes):
        ab = judge.compare_ordered(traj_a, traj_b, round_idx=2 * r)
        if position_swap:
            ba = judge.compare_ordered(traj_b, traj_a, round_idx=2 * r + 1)
            round_winner, is_cons = _resolve_ab_ba_pair(ab, ba)
        else:
            round_winner = "A" if ab == "first" else ("B" if ab == "second" else "tie")
            is_cons = True
        counts[round_winner] += 1
        if is_cons:
            consistent_rounds += 1

    if counts["A"] > counts["B"] and counts["A"] >= counts["tie"]:
        winner = "A"
    elif counts["B"] > counts["A"] and counts["B"] >= counts["tie"]:
        winner = "B"
    else:
        winner = "tie"

    confidence = round(counts[winner] / votes, 4)
    return PairwiseResult(
        uuid_a=traj_a.uuid,
        uuid_b=traj_b.uuid,
        winner=winner,
        vote_counts=counts,
        position_consistent=(consistent_rounds == votes),
        confidence=confidence,
        rounds=votes,
    )
