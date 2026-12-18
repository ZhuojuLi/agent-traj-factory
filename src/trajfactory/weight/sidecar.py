"""Orthogonal weight sidecar JSONL I/O and non-mutating SFT row reconciliation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trajfactory.schema import Trajectory
from trajfactory.weight.gated_weights import WeightedBlock

STRICT_SFT_KEYS: frozenset[str] = frozenset({"uuid", "messages", "tools"})
DEFAULT_ORTHOGONAL_STATUS: dict[str, Any] = {
    "answer_pass": "UNKNOWN",
    "hygiene_pass": "UNKNOWN",
    "provenance_verified": "UNKNOWN",
    "observation_verified": "UNKNOWN",
    "reasoning_verified": "UNKNOWN",
    "shortcut_reviewed": "UNKNOWN",
    "normal_stop": "UNKNOWN",
    "sft_eligible": "UNKNOWN",
    "dpo_eligible": "UNKNOWN",
}


@dataclass(slots=True)
class SidecarRecord:
    """Per-trajectory orthogonal weight and provenance sidecar entry."""

    uuid: str
    source_uuid: str
    window_index: int
    total_tokens: int
    supervised_tokens: int
    weighted_token_sum: float
    content_sha256: str
    block_weights: list[dict[str, Any]]
    token_weights: list[float]
    status: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_ORTHOGONAL_STATUS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "source_uuid": self.source_uuid,
            "window_index": self.window_index,
            "total_tokens": self.total_tokens,
            "supervised_tokens": self.supervised_tokens,
            "weighted_token_sum": self.weighted_token_sum,
            "content_sha256": self.content_sha256,
            "status": dict(self.status),
            "block_weights": list(self.block_weights),
            "token_weights": list(self.token_weights),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SidecarRecord:
        status = dict(DEFAULT_ORTHOGONAL_STATUS)
        status.update(dict(data.get("status", {})))
        return cls(
            uuid=str(data["uuid"]),
            source_uuid=str(data.get("source_uuid") or data["uuid"]),
            window_index=int(data.get("window_index", 0)),
            total_tokens=int(data["total_tokens"]),
            supervised_tokens=int(data["supervised_tokens"]),
            weighted_token_sum=float(data["weighted_token_sum"]),
            content_sha256=str(data["content_sha256"]),
            block_weights=list(data.get("block_weights", [])),
            token_weights=[float(w) for w in data.get("token_weights", [])],
            status=status,
        )


@dataclass(slots=True)
class ReconciliationReport:
    """Audit report reconciling clean 3-field SFT rows against orthogonal sidecar weights."""

    ok: bool
    checked_rows: int
    total_supervised_tokens: int
    total_weighted_tokens: float
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_rows": self.checked_rows,
            "total_supervised_tokens": self.total_supervised_tokens,
            "total_weighted_tokens": self.total_weighted_tokens,
            "errors": list(self.errors),
        }


def _sft_row_digest(row: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(row), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_sidecar_records(
    trajectories: Sequence[Trajectory],
    weighted_blocks: Sequence[WeightedBlock],
    status_by_uuid: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[SidecarRecord]:
    """Assemble per-trajectory SidecarRecords without mutating any Trajectory or SFT row."""
    blocks_by_uuid: defaultdict[str, list[WeightedBlock]] = defaultdict(list)
    for wb in weighted_blocks:
        blocks_by_uuid[wb.calibrated.span.uuid].append(wb)

    records: list[SidecarRecord] = []
    for traj in trajectories:
        t_blocks = sorted(
            blocks_by_uuid.get(traj.uuid, []),
            key=lambda b: b.calibrated.span.start_token,
        )
        tok_weights: list[float] = []
        sup_tok = 0
        w_sum = 0.0
        b_dicts: list[dict[str, Any]] = []

        for wb in t_blocks:
            cnt = wb.token_count
            tok_weights.extend([wb.weight] * cnt)
            if wb.weight > 0.0:
                sup_tok += cnt
            w_sum += wb.weight * cnt
            b_dicts.append(wb.to_dict())

        status = dict(DEFAULT_ORTHOGONAL_STATUS)
        if status_by_uuid and traj.uuid in status_by_uuid:
            for k, v in status_by_uuid[traj.uuid].items():
                status[k] = v

        records.append(
            SidecarRecord(
                uuid=traj.uuid,
                source_uuid=traj.source_uuid or traj.uuid,
                window_index=traj.window_index,
                total_tokens=traj.total_tokens(),
                supervised_tokens=sup_tok,
                weighted_token_sum=w_sum,
                content_sha256=traj.sft_row_sha256(),
                block_weights=b_dicts,
                token_weights=tok_weights,
                status=status,
            )
        )
    return records


def write_sidecar_jsonl(records: Iterable[SidecarRecord], path: str | Path) -> int:
    """Write orthogonal weight sidecar records to JSONL."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_sidecar_jsonl(path: str | Path) -> list[SidecarRecord]:
    """Read orthogonal weight sidecar records from JSONL."""
    out: list[SidecarRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                out.append(SidecarRecord.from_dict(json.loads(stripped)))
    return out


def reconcile_sft_and_sidecar(
    sft_rows: Sequence[Mapping[str, Any]],
    sidecars: Sequence[SidecarRecord],
    check_shard_conservation: bool = True,
) -> ReconciliationReport:
    """Verify strict 3-field SFT purity, 1:1 UUID alignment, SHA-256 match, and token counts."""
    errors: list[str] = []
    if len(sft_rows) != len(sidecars):
        errors.append(f"Row count mismatch: sft_rows={len(sft_rows)} vs sidecars={len(sidecars)}")

    seen_sft: set[str] = set()
    sft_by_uuid: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(sft_rows):
        keys = set(row.keys())
        if keys != STRICT_SFT_KEYS:
            errors.append(f"SFT row {idx} violates strict 3-field contract: keys={sorted(keys)}")
        uid = str(row.get("uuid", ""))
        if not uid:
            errors.append(f"SFT row {idx} has empty uuid")
        elif uid in seen_sft:
            errors.append(f"Duplicate SFT uuid {uid!r}")
        seen_sft.add(uid)
        sft_by_uuid[uid] = row

    seen_sc: set[str] = set()
    total_sup = 0
    total_w = 0.0

    for sc in sidecars:
        if sc.uuid in seen_sc:
            errors.append(f"Duplicate sidecar uuid {sc.uuid!r}")
        seen_sc.add(sc.uuid)
        row = sft_by_uuid.get(sc.uuid)
        if row is None:
            errors.append(f"Orphan sidecar uuid {sc.uuid!r} missing from SFT rows")
            continue

        actual_sha = _sft_row_digest(row)
        if actual_sha != sc.content_sha256:
            errors.append(f"SHA-256 mismatch on {sc.uuid!r}: SFT row mutated after weighting")

        if len(sc.token_weights) != sc.total_tokens:
            errors.append(
                f"Token weight length mismatch on {sc.uuid!r}: "
                f"{len(sc.token_weights)} != {sc.total_tokens}"
            )

        block_tok_sum = sum(int(b["token_count"]) for b in sc.block_weights)
        if block_tok_sum != sc.total_tokens:
            errors.append(
                f"Block token sum mismatch on {sc.uuid!r}: {block_tok_sum} != {sc.total_tokens}"
            )

        row_w_sum = sum(sc.token_weights)
        if abs(row_w_sum - sc.weighted_token_sum) > 1e-5:
            errors.append(
                f"Per-row weighted sum drift on {sc.uuid!r}: {row_w_sum} vs {sc.weighted_token_sum}"
            )

        total_sup += sc.supervised_tokens
        total_w += sc.weighted_token_sum

    missing_sc = seen_sft - seen_sc
    if missing_sc:
        errors.append(f"Missing sidecar records for SFT uuids: {sorted(missing_sc)}")

    if check_shard_conservation and abs(total_w - total_sup) >= 1e-5:
        errors.append(f"Shard token-weight conservation drift: {total_w} vs supervised={total_sup}")

    return ReconciliationReport(
        ok=len(errors) == 0,
        checked_rows=len(sft_rows),
        total_supervised_tokens=total_sup,
        total_weighted_tokens=total_w,
        errors=errors,
    )
