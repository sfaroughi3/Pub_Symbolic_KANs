"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.models.selection
Description: Discrete-structure selection machinery of the Symbolic-KAN:
the selection penalty that pushes every edge towards a single primitive,
the unit-gate penalty, the cosine temperature schedule of the Gumbel-softmax
gates, and the "hardening" utilities that snap the soft architecture to a
discrete one before the LBFGS phase (logit snapping, unit-gate snapping,
edge-mask freezing) plus the corresponding reporting helpers.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``symKanClass.py``).  The only change is
that the compute device is obtained through ``symkan.utils.get_device()``
instead of a module-level constant.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import math

import numpy as np
import torch

from symkan.models.network import SymbolicKAN
from symkan.utils.device import get_device
from symkan.utils.logging import log_print

__all__ = [
    "selection_penalty",
    "unit_gate_penalty",
    "schedule_tau",
    "maybe_snap_logits_to_argmax",
    "snap_unit_gates_to_bool",
    "freeze_edge_mask_from_conf",
    "report_architecture_for_lbfgs",
    "snapshot_soft_gates",
]


# ==========================================================
# Selection penalties & schedules
# ==========================================================
def selection_penalty(alphas, entropy_weight=0.2, nms_weight=0.1):
    """Pushes each edge towards selecting a single primitive."""
    if len(alphas) == 0:
        return torch.zeros((), device=get_device())
    A = torch.stack(alphas, dim=0)                    # [n_edges, M]
    max_term = 1.0 - A.max(dim=1).values.mean()
    eps = 1e-8
    entropy = -(A * (A + eps).log()).sum(dim=1).mean()
    with torch.no_grad():
        winners = torch.argmax(A, dim=1)
    mask = torch.zeros_like(A)
    mask[torch.arange(A.shape[0]), winners] = 1.0
    off_mass = (A * (1 - mask)).sum(dim=1).mean()
    return max_term + entropy_weight * entropy + nms_weight * off_mass


def unit_gate_penalty(all_unit_gates, weight: float):
    """Encourages unit gates -> 0 (many units OFF)."""
    if not all_unit_gates:
        return torch.tensor(0.0, device=get_device())
    gates = torch.stack(all_unit_gates)  # [num_units_total]
    return weight * gates.mean()


def schedule_tau(epoch, epochs, tau_start, tau_end):
    """Cosine temperature schedule for the Gumbel-softmax gates."""
    t = epoch / max(1, epochs - 1)
    return tau_end + 0.5 * (tau_start - tau_end) * (1 + math.cos(math.pi * t))


def maybe_snap_logits_to_argmax(model: SymbolicKAN, snap_strength=8.0):
    with torch.no_grad():
        for block in model.blocks:
            for phi in block.phi:
                k = int(torch.argmax(phi.gates))
                phi.gates[:] = -snap_strength
                phi.gates[k] = snap_strength


def snap_unit_gates_to_bool(model, threshold=0.5):
    for b in model.blocks:
        if getattr(b, "use_unit_gates", False) and b.unit_logit is not None:
            with torch.no_grad():
                probs = torch.sigmoid(b.unit_logit)
                hard = (probs > threshold).float()
                # map {0,1} back to logits (very negative / very positive)
                b.unit_logit.copy_(torch.log(hard + 1e-8) - torch.log(1 - hard + 1e-8))


@torch.no_grad()
def freeze_edge_mask_from_conf(model, unit_alive_threshold: float = 0.5):
    """
    Build a fixed edge_mask per block based on current edge confidences.

    For each unit j in each block:
      - Compute edge_conf[e] = max softmax(gates_e) over primitives.
      - Pick the best edge e* (argmax).
      - Set edge_mask[j, e*] = 1, others 0.

    The mask is then used by the forward pass (LBFGS phase), the
    symbolic evaluator, the audit and the visualizer.
    """
    for bi, block in enumerate(model.blocks):
        E = block.edges_per_unit
        J = block.hidden_units
        device = block.proj_w.device

        if E <= 0 or J <= 0:
            continue

        mask = torch.zeros(J, E, device=device)

        edge_idx = 0
        for uj in range(J):
            confs = []
            for e in range(E):
                phi_e = block.phi[edge_idx]
                gates = phi_e.gates.detach()
                alpha = torch.softmax(gates, dim=0)      # [M]
                confs.append(alpha.max().item())
                edge_idx += 1

            if len(confs) == 0:
                continue

            confs = np.array(confs, dtype=float)
            e_star = int(np.argmax(confs))
            mask[uj, e_star] = 1.0

        block.edge_mask = mask


def report_architecture_for_lbfgs(model, unit_alive_threshold: float = 0.5):
    """Log the active edge and primitive of every unit (used before LBFGS)."""
    lib = list(model.lib_names)
    log_print("\n[LBFGS Architecture] Active edge & primitive per unit:")

    for bi, block in enumerate(model.blocks):
        unit_alive_flags = None
        if hasattr(block, "unit_logit") and block.unit_logit is not None:
            logits_u = block.unit_logit.detach().cpu().view(-1)
            probs_u = torch.sigmoid(logits_u)
            unit_alive_flags = probs_u > unit_alive_threshold

        edge_idx = 0
        for uj in range(block.hidden_units):
            active_edges = []

            for e in range(block.edges_per_unit):
                phi_e = block.phi[edge_idx]
                g = phi_e.gates.detach().cpu()
                k = int(torch.argmax(g).item())
                prim_name = lib[k]

                mask_val = 1.0
                if hasattr(block, "edge_mask") and block.edge_mask is not None:
                    mask_val = block.edge_mask[uj, e].item()

                if mask_val >= 0.5:
                    active_edges.append((e, prim_name))

                edge_idx += 1

            if unit_alive_flags is not None and uj < len(unit_alive_flags):
                alive = bool(unit_alive_flags[uj].item())
                status = "Alive" if alive else "Killed"
            else:
                status = "Alive"

            log_print(f"  block {bi} unit {uj:02d}: {active_edges} - UNIT {status}")


def snapshot_soft_gates(model):
    """Store a copy of the soft (pre-snap) gate logits for plotting/reporting."""
    with torch.no_grad():
        for b in model.blocks:
            for phi in b.phi:
                if hasattr(phi, "gates") and phi.gates is not None:
                    phi.gates_soft = phi.gates.detach().clone()
            if hasattr(b, "unit_logit") and b.unit_logit is not None:
                b.unit_logit_soft = b.unit_logit.detach().clone()
