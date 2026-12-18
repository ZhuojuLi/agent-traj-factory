"""Deterministic receipt verification, zero-cost heuristics, and pluggable LLM judges."""

from __future__ import annotations

from trajfactory.judge.heuristics import (
    HeuristicFlag,
    HeuristicReport,
    score_trajectory_heuristics,
)
from trajfactory.judge.llm_judge import (
    JudgeVerdict,
    MockJudge,
    OpenAIHTTPJudge,
    PairwiseResult,
    evaluate_pairwise_with_voting,
)
from trajfactory.judge.receipt_verify import (
    ReceiptVerificationReport,
    ReceiptViolation,
    claims_success,
    is_failed_receipt,
    verify_trajectory_receipts,
)

__all__ = [
    "HeuristicFlag",
    "HeuristicReport",
    "JudgeVerdict",
    "MockJudge",
    "OpenAIHTTPJudge",
    "PairwiseResult",
    "ReceiptVerificationReport",
    "ReceiptViolation",
    "claims_success",
    "evaluate_pairwise_with_voting",
    "is_failed_receipt",
    "score_trajectory_heuristics",
    "verify_trajectory_receipts",
]
