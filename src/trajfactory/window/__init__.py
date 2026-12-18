"""Transaction-safe atomic windowing and 0%-leakage connected-component Train/Val splitting."""

from __future__ import annotations

from trajfactory.window.atomic_window import (
    AtomicTransaction,
    WindowConfig,
    WindowSummary,
    extract_edited_paths,
    extract_read_paths,
    group_atomic_transactions,
    window_trajectories,
    window_trajectory,
)
from trajfactory.window.dedup_split import (
    SplitConfig,
    SplitResult,
    build_connected_components,
    compute_effective_task_hash,
    resolve_effective_task_text,
    split_train_val,
    strip_harness_boilerplate,
)

__all__ = [
    "AtomicTransaction",
    "SplitConfig",
    "SplitResult",
    "WindowConfig",
    "WindowSummary",
    "build_connected_components",
    "compute_effective_task_hash",
    "extract_edited_paths",
    "extract_read_paths",
    "group_atomic_transactions",
    "resolve_effective_task_text",
    "split_train_val",
    "strip_harness_boilerplate",
    "window_trajectories",
    "window_trajectory",
]
