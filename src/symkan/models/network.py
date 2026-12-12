"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.models.network
Description: The Symbolic-KAN model.  An edge evaluates a Gumbel-softmax
gated mixture over a library of primitives; a unit keeps exactly one of its
candidate edges through a straight-through Top-1 mask; a network stacks
``num_blocks`` of such units with a linear readout, and optionally carries
trainable scalars for the unknown parameters of inverse problems.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``symKanClass.py``, Van der Pol version,
which is a superset of the Laplace / reaction-diffusion versions: it
supports several outputs and a per-parameter list of initial values for
the unknown PDE parameters).

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from symkan.primitives import PrimitiveLibrary

__all__ = [
    "SymbolicPrimitive",
    "GatedLibraryKAN1D",
    "SymbolicKANBlock",
    "SymbolicKAN",
    "straight_through_top1",
]


# ==========================================================
# Symbolic-KAN (one selection per unit)
# ==========================================================
class SymbolicPrimitive(nn.Module):
    """One candidate function on an edge: amp * phi(gamma * x + beta) + bias."""

    def __init__(self, kind: str, use_beta: bool = False, use_bias: bool = False):
        super().__init__()
        self.kind = kind
        self.gamma_raw = nn.Parameter(torch.tensor(0.7))
        self.amp_raw   = nn.Parameter(torch.tensor(0.7))

        # Conditional trainable vs frozen parameters
        if use_beta:
            self.beta_raw = nn.Parameter(torch.tensor(0.0))  # Trainable beta
        else:
            self.register_buffer('beta_raw', torch.tensor(0.0))  # Fixed zero beta

        if use_bias:
            self.bias_raw = nn.Parameter(torch.tensor(0.0))  # Trainable bias
        else:
            self.register_buffer('bias_raw', torch.tensor(0.0))  # Fixed zero bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = 3.0 * torch.tanh(self.gamma_raw)
        amp   = 3.0 * torch.tanh(self.amp_raw)
        beta  = 1.0 * torch.tanh(self.beta_raw)  # If frozen, stays 0
        bias  = 1.0 * torch.tanh(self.bias_raw)  # If frozen, stays 0
        z = gamma * x + beta
        y = PrimitiveLibrary.apply(self.kind, z)
        return amp * y + bias


class GatedLibraryKAN1D(nn.Module):
    """One edge: a Gumbel-softmax gated mixture over the primitive library."""

    def __init__(self, lib, tau_init=1.5, hard=False, use_prim_beta: bool = False, use_prim_bias: bool = False):
        super().__init__()
        self.lib_names = list(lib)
        self.prims = nn.ModuleList([SymbolicPrimitive(k, use_beta=use_prim_beta, use_bias=use_prim_bias) for k in self.lib_names])
        # gate logits (alphas), small random initial values
        self.gates = nn.Parameter(0.005 * torch.randn(len(self.prims)))
        self.register_buffer("tau", torch.tensor(float(tau_init)))
        self.hard = hard

    def set_temperature(self, tau: float):
        self.tau.fill_(float(tau))

    def forward(self, x: torch.Tensor):
        # soft during Adam; hardened before LBFGS
        alpha = F.gumbel_softmax(self.gates, tau=float(self.tau.item()), hard=self.hard)
        vals = torch.stack([p(x) for p in self.prims], dim=-1)  # [..., M]
        y = torch.sum(vals * alpha, dim=-1)
        return y, alpha


class SymbolicKANBlock(nn.Module):
    """
    One layer of units. Each unit has `edges_per_unit` candidate edges and
    keeps EXACTLY ONE of them via a Top-1 mask (straight-through estimator).
    """
    def __init__(self, in_dim, hidden_units, edges_per_unit, lib, tau_init=1.5, hard=False, residual=True,
                 train_proj_b: bool = True, use_prim_beta: bool = False, use_prim_bias: bool = False, use_unit_gates: bool = True):
        super().__init__()
        self.hidden_units = hidden_units
        self.edges_per_unit = edges_per_unit
        self.residual = residual
        self.use_unit_gates = use_unit_gates
        # UNIT-KILLING: per-unit logits; sigmoid(unit_logit[j]) is the gate for unit j.
        if self.use_unit_gates:
            self.unit_logit = nn.Parameter(torch.zeros(hidden_units))
        else:
            self.register_parameter("unit_logit", None)

        self.proj_w = nn.Parameter(torch.randn(hidden_units, edges_per_unit, in_dim) * 0.4)
        if train_proj_b:
            self.proj_b = nn.Parameter(torch.zeros(hidden_units, edges_per_unit))
        else:
            self.register_buffer('proj_b', torch.zeros(hidden_units, edges_per_unit))
        self.phi = nn.ModuleList([
            GatedLibraryKAN1D(lib=lib, tau_init=tau_init, hard=hard, use_prim_beta=use_prim_beta, use_prim_bias=use_prim_bias)
            for _ in range(hidden_units * edges_per_unit)
        ])
        self.post = nn.Identity()  # KART-style: no post mixing
        # persistent edge-mask (one per unit, per edge); None means "use dynamic ST mask"
        self.register_buffer("edge_mask", None)

    def set_temperature(self, tau: float):
        for m in self.phi:
            m.set_temperature(tau)

    def forward(self, x: torch.Tensor, h_in=None):
        units_out = []
        all_alphas = []
        unit_gates = []  # collect soft gates for regularization
        edge_g = 0
        for j in range(self.hidden_units):
            edge_vals, edge_conf = [], []
            for e in range(self.edges_per_unit):
                s = x @ self.proj_w[j, e, :].unsqueeze(-1) + self.proj_b[j, e]  # [N,1]
                y, a = self.phi[edge_g](s.squeeze(-1))                           # y:[N], a:[M]
                edge_vals.append(y.unsqueeze(-1))
                conf = torch.max(torch.softmax(self.phi[edge_g].gates, dim=0))   # max prob across primitives
                edge_conf.append(conf)
                all_alphas.append(a)
                edge_g += 1
            H = torch.cat(edge_vals, dim=1)                                      # [N,E]

            if self.edge_mask is None:
                # --- dynamic selection (training phase) ---
                conf = torch.stack(edge_conf, dim=0)     # [E]
                score = torch.softmax(conf / 1.0, dim=0)
                mask = straight_through_top1(score)      # [E] one-hot
            else:
                # --- frozen architecture (LBFGS phase) ---
                mask = self.edge_mask[j].to(H.device)    # [E], 0/1

            h_j = (H * mask.unsqueeze(0)).sum(dim=1, keepdim=True)              # [N,1]

            # UNIT-KILLING: apply per-unit gate; when gate ~ 0 this unit is effectively killed.
            if self.use_unit_gates:
                gate_prob = torch.sigmoid(self.unit_logit[j])  # scalar in (0,1)
                if self.training:
                    gate = gate_prob           # soft gate during training
                else:
                    gate = (gate_prob > 0.5).float()  # hard gate at eval/export
                h_j = gate * h_j               # [N,1]
                unit_gates.append(gate_prob)   # keep soft prob for penalty

            units_out.append(h_j)
        h = torch.cat(units_out, dim=1)                                          # [N,H]
        h_lin = h  # post is Identity
        if self.residual and (h_in is not None) and (h_in.shape == h_lin.shape):
            return h_in + h_lin, all_alphas, unit_gates

        if self.use_unit_gates:
            return h_lin, all_alphas, unit_gates
        else:
            return h_lin, all_alphas, None


class SymbolicKAN(nn.Module):
    """
    The full network: `num_blocks` SymbolicKANBlocks followed by a linear
    readout to `output_dim` outputs.  Optional trainable scalars
    (`inverse_params`) hold the unknown PDE parameters of inverse problems.
    """
    def __init__(self, in_dim=1, hidden_units=16, edges_per_unit=3, num_blocks=2,
                 tau_init=1.5, hard=False, residual=True, lib=None,
                 train_proj_b: bool = True,
                 train_prim_beta: bool = False,
                 train_prim_bias: bool = False,
                 train_readout_bias: bool = False,
                 use_unit_gates: bool = True,
                 use_inverse_params: bool = False,
                 num_inverse_params: int = 0,
                 inverse_init: float = 0.1,
                 inverse_init_list: list = None,
                 output_dim: int = 1):
        super().__init__()
        if lib is None:
            lib = ("id", "x", "x2", "x3", "sin", "cos", "exp", "tanh")
        self.train_proj_b = bool(train_proj_b)
        self.use_prim_beta = bool(train_prim_beta)
        self.use_prim_bias = bool(train_prim_bias)
        self.use_unit_gates = bool(use_unit_gates)
        self.output_dim = int(output_dim)

        # ----------------------------------------------------
        # Optional inverse parameters for PDE identification
        # ----------------------------------------------------
        self.use_inverse_params = False
        self.num_inverse_params = 0
        self.inverse_params = nn.ParameterList()

        if use_inverse_params and num_inverse_params > 0:
            self.use_inverse_params = True
            self.num_inverse_params = int(num_inverse_params)

            if inverse_init_list is not None and len(inverse_init_list) == num_inverse_params:
                for init_val in inverse_init_list:
                    p = nn.Parameter(torch.tensor(float(init_val), dtype=torch.float32))
                    self.inverse_params.append(p)
            else:
                for _ in range(num_inverse_params):
                    p = nn.Parameter(torch.tensor(float(inverse_init), dtype=torch.float32))
                    self.inverse_params.append(p)

        blocks = []
        for b in range(num_blocks):
            this_in = in_dim if b == 0 else hidden_units
            blocks.append(
                SymbolicKANBlock(
                    in_dim=this_in,
                    hidden_units=hidden_units,
                    edges_per_unit=edges_per_unit,
                    lib=lib,
                    tau_init=tau_init,
                    hard=hard,
                    residual=residual,
                    train_proj_b=train_proj_b,
                    use_prim_beta=train_prim_beta,
                    use_prim_bias=train_prim_bias,
                    use_unit_gates=use_unit_gates
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.readout = nn.Linear(hidden_units, output_dim, bias=bool(train_readout_bias))
        self.lib_names = list(lib)

    def set_temperature(self, tau: float):
        for b in self.blocks:
            b.set_temperature(tau)

    def forward(self, X: torch.Tensor):
        """Returns (output [N,output_dim], list of edge alphas, hidden h, list of unit gates)."""
        h = None
        all_alphas = []
        all_unit_gates = []
        for b in self.blocks:
            block_in = X if h is None else h
            if b.use_unit_gates:
                h, alphas, unit_gates = b(block_in, h)
                if unit_gates is not None:
                    all_unit_gates.extend(unit_gates)
            else:
                h, alphas, _ = b(block_in, h)
            all_alphas.extend(alphas)
        v = self.readout(h)
        return v, all_alphas, h, all_unit_gates


# ==========================================================
# Straight-through Top-1 (used by SymbolicKANBlock.forward)
# ==========================================================
def straight_through_top1(scores: torch.Tensor):
    """Hard one-hot via straight-through estimator."""
    if scores.dim() == 1:
        idx = torch.argmax(scores)
        hard = torch.zeros_like(scores); hard[idx] = 1.0
    else:
        idx = torch.argmax(scores, dim=-1, keepdim=True)
        hard = torch.zeros_like(scores).scatter_(-1, idx, 1.0)
    return (hard - scores).detach() + scores

