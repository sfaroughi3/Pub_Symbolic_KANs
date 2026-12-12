"""The Symbolic-KAN model and its discrete-selection machinery."""

from symkan.models.network import (
    GatedLibraryKAN1D,
    SymbolicKAN,
    SymbolicKANBlock,
    SymbolicPrimitive,
    straight_through_top1,
)
from symkan.models.selection import (
    freeze_edge_mask_from_conf,
    maybe_snap_logits_to_argmax,
    report_architecture_for_lbfgs,
    schedule_tau,
    selection_penalty,
    snap_unit_gates_to_bool,
    snapshot_soft_gates,
    unit_gate_penalty,
)

__all__ = [
    "SymbolicPrimitive",
    "GatedLibraryKAN1D",
    "SymbolicKANBlock",
    "SymbolicKAN",
    "straight_through_top1",
    "selection_penalty",
    "unit_gate_penalty",
    "schedule_tau",
    "maybe_snap_logits_to_argmax",
    "snap_unit_gates_to_bool",
    "freeze_edge_mask_from_conf",
    "report_architecture_for_lbfgs",
    "snapshot_soft_gates",
]
