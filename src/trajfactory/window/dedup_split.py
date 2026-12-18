"""Boilerplate stripping, indirect task resolution, and 0%-leakage connected-component splitting."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trajfactory.schema import Trajectory, tokenize_text

_BOILERPLATE_TAG_RE = re.compile(
    r"<(?P<tag>environment_context|system-reminder|system_reminder|workspace_context|"
    r"ide_context|current_date|session_metadata)\b[^>]*>.*?</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)
_EPHEMERAL_PATH_RE = re.compile(r"/(?:tmp|var/tmp|workspace)/run_[a-zA-Z0-9_.-]+")
_WHITESPACE_RE = re.compile(r"\s+")
_TASK_SPEC_FILENAMES: frozenset[str] = frozenset(
    {
        "instruction.md",
        "instructions.md",
        "task.md",
        "problem.md",
        "prompt.md",
        "prompt.txt",
        "task_description.md",
        "spec.md",
    }
)
_CAT_SPEC_RE = re.compile(
    r"\b(?:cat|head|less)\s+(?:[^\s;|&]*/)?("
    + "|".join(re.escape(x) for x in sorted(_TASK_SPEC_FILENAMES))
    + r")\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class SplitConfig:
    """Parameters for connected-component deduplication and stratified Train/Val split."""

    val_ratio: float = 0.1
    seed: int = 42
    ngram_size: int = 13
    jaccard_threshold: float = 0.80


@dataclass(slots=True)
class SplitResult:
    """Zero-overlap stratified Train/Val split output and audit metrics."""

    train: list[Trajectory]
    val: list[Trajectory]
    num_components: int
    train_task_hashes: set[str]
    val_task_hashes: set[str]
    overlap_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_count": len(self.train),
            "val_count": len(self.val),
            "num_components": self.num_components,
            "unique_train_tasks": len(self.train_task_hashes),
            "unique_val_tasks": len(self.val_task_hashes),
            "overlap_count": self.overlap_count,
            "overlap_rate": 0.0
            if not self.val_task_hashes
            else self.overlap_count / len(self.val_task_hashes),
        }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def strip_harness_boilerplate(text: str) -> str:
    """Remove harness XML wrappers (<environment_context>, <system-reminder>, etc.)."""
    if not text:
        return ""
    cleaned = _BOILERPLATE_TAG_RE.sub(" ", text)
    cleaned = _EPHEMERAL_PATH_RE.sub("<RUN_DIR>", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _extract_task_file_reads(traj: Trajectory) -> list[str]:
    """Extract normalized text of indirect task files (e.g., instruction.md) read during rollout."""
    calls_by_id = traj.call_map()
    resolved: list[str] = []
    for turn in traj.turns:
        for rc in turn.receipts:
            if rc.exit_code not in (None, 0) or not rc.output.strip():
                continue
            call = calls_by_id.get(rc.call_id)
            if call is None:
                continue
            args = call.arguments_dict()
            is_spec_file = False
            for key in ("path", "file_path", "target_file", "filename"):
                val = args.get(key)
                if isinstance(val, str) and Path(val.strip()).name.lower() in _TASK_SPEC_FILENAMES:
                    is_spec_file = True
                    break
            if not is_spec_file:
                cmd = str(args.get("command") or args.get("cmd") or "")
                if _CAT_SPEC_RE.search(cmd):
                    is_spec_file = True
            if is_spec_file:
                norm_body = strip_harness_boilerplate(rc.output).lower()
                if norm_body and norm_body not in resolved:
                    resolved.append(norm_body)
    return resolved


def _is_pointer_prompt(prompt_norm: str) -> bool:
    words = [w.lower() for w in tokenize_text(prompt_norm) if w.isalnum()]
    if len(words) <= 22:
        for spec_name in _TASK_SPEC_FILENAMES:
            stem = spec_name.split(".")[0]
            if stem in words or spec_name in prompt_norm.lower():
                return True
    return len(words) <= 8


def resolve_effective_task_text(traj: Trajectory) -> str:
    """Resolve canonical task specification after stripping wrappers and reading task files."""
    user_chunks = [
        strip_harness_boilerplate(t.content)
        for t in traj.turns
        if t.role == "user" and t.content.strip()
    ]
    first_prompt = user_chunks[0] if user_chunks else ""
    spec_reads = _extract_task_file_reads(traj)

    if spec_reads and (not first_prompt or _is_pointer_prompt(first_prompt)):
        canonical = "\n".join(spec_reads)
    elif spec_reads:
        canonical = f"{first_prompt.lower()}\n" + "\n".join(spec_reads)
    elif first_prompt:
        canonical = first_prompt.lower()
    else:
        fallback = " ".join(strip_harness_boilerplate(t.content) for t in traj.turns[:2])
        canonical = fallback.lower()
    return _WHITESPACE_RE.sub(" ", canonical).strip()


def compute_effective_task_hash(traj: Trajectory) -> str:
    """Compute SHA-256 hash of the resolved effective task text."""
    eff = resolve_effective_task_text(traj)
    return hashlib.sha256(eff.encode("utf-8")).hexdigest()


def _shingle_set(text: str, ngram_size: int) -> frozenset[str]:
    words = [w for w in tokenize_text(text.lower()) if w.isalnum()]
    if not words:
        return frozenset()
    k = min(ngram_size, len(words))
    return frozenset(" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


def build_connected_components(
    trajectories: Sequence[Trajectory],
    ngram_size: int = 13,
    jaccard_threshold: float = 0.80,
) -> tuple[list[list[int]], list[str]]:
    """Group trajectories into global connected components via exact keys and n-gram Jaccard."""
    n = len(trajectories)
    if n == 0:
        return [], []

    uf = _UnionFind(n)
    task_hashes: list[str] = []
    eff_texts: list[str] = []
    by_key: dict[str, int] = {}

    for idx, traj in enumerate(trajectories):
        eff = resolve_effective_task_text(traj)
        eff_texts.append(eff)
        th = hashlib.sha256(eff.encode("utf-8")).hexdigest()
        task_hashes.append(th)

        keys = [f"th:{th}", f"src:{traj.source_uuid or traj.uuid}"]
        if "task_id" in traj.metadata and traj.metadata["task_id"]:
            keys.append(f"tid:{traj.metadata['task_id']}")
        for spec_body in _extract_task_file_reads(traj):
            sh = hashlib.sha256(spec_body.encode("utf-8")).hexdigest()
            keys.append(f"spec:{sh}")

        for k in keys:
            if k in by_key:
                uf.union(idx, by_key[k])
            else:
                by_key[k] = idx

    if jaccard_threshold < 1.0 and n > 1:
        rep_shingles: dict[int, frozenset[str]] = {}
        inverted: defaultdict[str, list[int]] = defaultdict(list)
        for idx in range(n):
            root = uf.find(idx)
            if root in rep_shingles:
                continue
            sh = _shingle_set(eff_texts[idx], ngram_size)
            if not sh:
                continue
            rep_shingles[root] = sh
            for gram in sh:
                inverted[gram].append(root)

        checked: set[tuple[int, int]] = set()
        for candidates in inverted.values():
            if len(candidates) < 2:
                continue
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    a, b = candidates[i], candidates[j]
                    if uf.find(a) == uf.find(b):
                        continue
                    pair = (min(a, b), max(a, b))
                    if pair in checked:
                        continue
                    checked.add(pair)
                    sa, sb = rep_shingles[a], rep_shingles[b]
                    inter = len(sa & sb)
                    union_sz = len(sa | sb)
                    if union_sz > 0 and (inter / union_sz) >= jaccard_threshold:
                        uf.union(a, b)

    # Ensure identical effective_task_hash always shares a single component.
    by_hash: dict[str, int] = {}
    for idx, th in enumerate(task_hashes):
        if th in by_hash:
            uf.union(idx, by_hash[th])
        else:
            by_hash[th] = idx

    comp_map: defaultdict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[uf.find(idx)].append(idx)
    components = sorted(comp_map.values(), key=lambda idxs: idxs[0])
    return components, task_hashes


def _component_stratum(trajectories: Sequence[Trajectory], comp: list[int]) -> str:
    first = trajectories[comp[0]]
    domain = str(first.metadata.get("domain") or first.metadata.get("category") or "general")
    avg_steps = sum(trajectories[i].assistant_steps() for i in comp) / max(1, len(comp))
    horizon = "long" if avg_steps >= 5 else "short"
    return f"{domain}:{horizon}"


def split_train_val(
    trajectories: Sequence[Trajectory],
    config: SplitConfig | None = None,
) -> SplitResult:
    """Emit 0%-overlap stratified Train/Val splits at connected-component granularity."""
    cfg = config if config is not None else SplitConfig()
    if not (0.0 <= cfg.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {cfg.val_ratio}")

    if not trajectories:
        return SplitResult([], [], 0, set(), set(), 0)

    components, task_hashes = build_connected_components(
        trajectories,
        ngram_size=cfg.ngram_size,
        jaccard_threshold=cfg.jaccard_threshold,
    )

    if len(components) == 1 or cfg.val_ratio == 0.0:
        t_hashes = set(task_hashes)
        return SplitResult(list(trajectories), [], len(components), t_hashes, set(), 0)

    by_stratum: defaultdict[str, list[list[int]]] = defaultdict(list)
    for comp in components:
        by_stratum[_component_stratum(trajectories, comp)].append(comp)

    val_comp_ids: set[int] = set()
    comp_id_lookup = {comp[0]: cid for cid, comp in enumerate(components)}

    for stratum in sorted(by_stratum):
        s_comps = by_stratum[stratum]
        ranked = sorted(
            s_comps,
            key=lambda c: hashlib.sha256(
                f"{cfg.seed}:{task_hashes[c[0]]}:{len(c)}".encode()
            ).hexdigest(),
        )
        stratum_rows = sum(len(c) for c in ranked)
        target_val = round(stratum_rows * cfg.val_ratio)
        acc = 0
        for c in ranked[:-1]:
            if acc < target_val and (acc + len(c)) <= max(target_val, len(c)):
                val_comp_ids.add(comp_id_lookup[c[0]])
                acc += len(c)

    if not val_comp_ids and cfg.val_ratio > 0.0 and len(components) >= 2:
        smallest_ranked = sorted(
            range(len(components)),
            key=lambda cid: (
                len(components[cid]),
                hashlib.sha256(f"{cfg.seed}:{cid}".encode()).hexdigest(),
            ),
        )
        val_comp_ids.add(smallest_ranked[0])

    if len(val_comp_ids) == len(components):
        val_comp_ids.remove(max(val_comp_ids))

    train_out: list[Trajectory] = []
    val_out: list[Trajectory] = []
    train_hashes: set[str] = set()
    val_hashes: set[str] = set()

    for cid, comp in enumerate(components):
        is_val = cid in val_comp_ids
        for idx in comp:
            if is_val:
                val_out.append(trajectories[idx])
                val_hashes.add(task_hashes[idx])
            else:
                train_out.append(trajectories[idx])
                train_hashes.add(task_hashes[idx])

    overlap = len(train_hashes & val_hashes)
    if overlap != 0:
        raise AssertionError(f"Train/Val task hash overlap must be 0, got {overlap}")

    return SplitResult(
        train=train_out,
        val=val_out,
        num_components=len(components),
        train_task_hashes=train_hashes,
        val_task_hashes=val_hashes,
        overlap_count=overlap,
    )
