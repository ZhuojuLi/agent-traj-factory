"""6-region block NLL calibration, correctness-gated weighting, and orthogonal sidecars."""

from __future__ import annotations

from trajfactory.weight.block_nll import (
    REGIONS,
    BlockSpan,
    CalibratedBlock,
    OLSGroupModel,
    calibrate_blocks_ols,
    extract_trajectory_blocks,
    partition_turn_spans,
)
from trajfactory.weight.gated_weights import (
    GatedWeightConfig,
    ShardWeightResult,
    WeightedBlock,
    compute_gated_weights,
)
from trajfactory.weight.sidecar import (
    ReconciliationReport,
    SidecarRecord,
    build_sidecar_records,
    read_sidecar_jsonl,
    reconcile_sft_and_sidecar,
    write_sidecar_jsonl,
)

__all__ = [
    "REGIONS",
    "BlockSpan",
    "CalibratedBlock",
    "GatedWeightConfig",
    "OLSGroupModel",
    "ReconciliationReport",
    "ShardWeightResult",
    "SidecarRecord",
    "WeightedBlock",
    "build_sidecar_records",
    "calibrate_blocks_ols",
    "compute_gated_weights",
    "extract_trajectory_blocks",
    "partition_turn_spans",
    "read_sidecar_jsonl",
    "reconcile_sft_and_sidecar",
    "write_sidecar_jsonl",
]
