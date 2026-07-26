"""Symbolic--KAN: Kolmogorov-Arnold Networks with Discrete Symbolic Structure  
   for Interpretable Learning

DEVELOPED AT:  
    Department of Chemical Engineering  
    University of Utah, Salt Lake City  
    Utah 84112, USA  

ORIGINAL AUTHOR:  
    Prof. Salah A. Faroughi  

CODE MODIFICATIONS AND IMPROVEMENTS:  
    Dr. Farinaz Mostajeran  


MIT License

Copyright (c) 2024 Prof. Salah A. Faroughi  


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


import os, math, time, json, csv
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import required utils
from primitiveUtil import *


# -------------------- Device & run dir --------------------
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
torch.set_default_dtype(torch.float32)

         
LOG_PATH = None

def set_log_path_symKAN(path):
    global LOG_PATH
    LOG_PATH = path

def log_print(*args):
    global LOG_PATH
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    if LOG_PATH is not None:
        with open(LOG_PATH, "a") as f:
            f.write(msg + "\n")
# ==========================================================
# Symbolic-KAN (one selection per unit)
# ==========================================================
class SymbolicPrimitive(nn.Module):
    def __init__(self, kind: str, use_beta: bool = False, use_bias: bool = False):
        super().__init__()
        self.kind = kind
        self.gamma_raw = nn.Parameter(torch.tensor(0.7))
        self.amp_raw   = nn.Parameter(torch.tensor(0.7))

        # Conditional trainable vs frozen parameters
        if use_beta:
            self.beta_raw = nn.Parameter(torch.tensor(0.0))  # Trainable β
        else:
            self.register_buffer('beta_raw', torch.tensor(0.0))  # Fixed zero β

        if use_bias:
            self.bias_raw = nn.Parameter(torch.tensor(0.0))  # Trainable bias
        else:
            self.register_buffer('bias_raw', torch.tensor(0.0))  # Fixed zero bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = 3.0 * torch.tanh(self.gamma_raw)
        amp   = 3.0 * torch.tanh(self.amp_raw)
        beta  = 1.0 *torch.tanh(self.beta_raw)  # If frozen, stays 0
        bias  = 1.0 *torch.tanh(self.bias_raw)  # If frozen, stays 0
        z = gamma * x + beta
        
        y = PrimitiveLibrary.apply(self.kind, z)
       
        return amp * y + bias

class GatedLibraryKAN1D(nn.Module):
    def __init__(self, lib, tau_init=1.5, hard=False, use_prim_beta: bool = False, use_prim_bias: bool = False):
        super().__init__()
        self.lib_names = list(lib)
        self.prims = nn.ModuleList([SymbolicPrimitive(k, use_beta=use_prim_beta, use_bias=use_prim_bias) for k in self.lib_names])
        # zero initial
        # self.gates = nn.Parameter(torch.zeros(len(self.prims)))  # logits alphas
        
        # random initial
        self.gates = nn.Parameter(0.005 * torch.randn(len(self.prims)))
        
        # tiny deterministic asymmetry  initial
#        vals = torch.linspace(-0.001, 0.001, len(self.prims))
#        self.gates = nn.Parameter(vals)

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
    EXACTLY ONE edge per unit via Top-1 mask (straight-through).
    """
    def __init__(self, in_dim, hidden_units, edges_per_unit, lib, tau_init=1.5, hard=False, residual=True,
                 train_proj_b: bool = True, use_prim_beta: bool = False, use_prim_bias: bool = False, use_unit_gates: bool = True):
        super().__init__()
        self.hidden_units = hidden_units
        self.edges_per_unit = edges_per_unit
        self.residual = residual
        self.use_unit_gates = use_unit_gates
        # >>> UNIT-KILLING: per-unit logits; sigmoid(unit_logit[j]) is gate for unit j.
        # You can drive these logits very negative to kill a unit (its output becomes ~0).

        if self.use_unit_gates:
            # one gate logit per unit, init ~ 0 -> sigmoid ~ 0.5 (unit “half-on”)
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
        # persistent edge-mask (one per unit, per edge)
        # default None means "use dynamic ST mask"
        self.register_buffer("edge_mask", None)
        
    def set_temperature(self, tau: float):
        for m in self.phi:
            m.set_temperature(tau)
    def forward(self, x: torch.Tensor, h_in: torch.Tensor | None = None):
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
            
            # >>> UNIT-KILLING: apply per-unit gate; when gate≈0 this unit is effectively killed.
            if self.use_unit_gates:
                gate_prob = torch.sigmoid(self.unit_logit[j])  # scalar in (0,1)
                if self.training:
                    gate = gate_prob           # soft gate during training
                else:
                    # hard gate at eval/export: 0 or 1
                    gate = (gate_prob > 0.5).float()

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
    def __init__(self, in_dim=1, hidden_units=16, edges_per_unit=3, num_blocks=2,
                 tau_init=1.5, hard=False, residual=True, lib=None,
                 train_proj_b: bool = True,
                 train_prim_beta: bool = False,
                 train_prim_bias: bool = False,
                 train_readout_bias: bool = False,
                 use_unit_gates: bool = True,
                 use_inverse_params: bool = False,
                 num_inverse_params: int = 0,
                 inverse_init: float = 0.1):
        super().__init__()
        if lib is None:
            lib = ("id","x","x2","x3","sin","cos","exp","tanh")
        self.train_proj_b = bool(train_proj_b)
        self.use_prim_beta = bool(train_prim_beta)
        self.use_prim_bias = bool(train_prim_bias)
        self.use_unit_gates = bool(use_unit_gates)

        # ----------------------------------------------------
        # Optional inverse parameters for PDE identification
        # ----------------------------------------------------
        self.use_inverse_params = False
        self.num_inverse_params = 0
        self.inverse_params = nn.ParameterList()

        if use_inverse_params and num_inverse_params > 0:
            self.use_inverse_params = True
            self.num_inverse_params = int(num_inverse_params)
            for _ in range(num_inverse_params):
                p = nn.Parameter(torch.tensor(float(inverse_init), dtype=torch.float32))
                self.inverse_params.append(p)

        blocks = []
        for b in range(num_blocks):
            this_in = in_dim if b == 0 else hidden_units   # <<< correct per-block input width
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
        self.readout = nn.Linear(hidden_units, 1, bias=bool(train_readout_bias))
        # self.readout.weight.requires_grad_(False)   
        self.lib_names = list(lib)

    def set_temperature(self, tau: float):
        for b in self.blocks:
            b.set_temperature(tau)

    def forward(self, X: torch.Tensor):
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
# Selection penalties & schedules & Straight Through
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
    
def selection_penalty(alphas, entropy_weight=0.2, nms_weight=0.1):
    if len(alphas) == 0:
        return torch.zeros((), device=DEVICE)
    A = torch.stack(alphas, dim=0)                    # [n_edges, M]
    max_term = 1.0 - A.max(dim=1).values.mean()
    eps = 1e-8
    entropy = -(A * (A+eps).log()).sum(dim=1).mean()
    with torch.no_grad():
        winners = torch.argmax(A, dim=1)
    mask = torch.zeros_like(A)
    mask[torch.arange(A.shape[0]), winners] = 1.0
    off_mass = (A * (1 - mask)).sum(dim=1).mean()
    return max_term + entropy_weight*entropy + nms_weight*off_mass
def unit_gate_penalty(all_unit_gates, weight: float):
    if not all_unit_gates:
        return torch.tensor(0.0, device=DEVICE)
    gates = torch.stack(all_unit_gates)  # [num_units_total]
    # Encourage gates → 0 (many units OFF)
    return weight * gates.mean()
def schedule_tau(epoch, epochs, tau_start, tau_end):
    t = epoch / max(1, epochs - 1)
    return tau_end + 0.5*(tau_start - tau_end)*(1 + math.cos(math.pi * t))

def maybe_snap_logits_to_argmax(model: SymbolicKAN, snap_strength=8.0):
    with torch.no_grad():
        for block in model.blocks:
            for phi in block.phi:
                k = int(torch.argmax(phi.gates))
                phi.gates[:] = -snap_strength
                phi.gates[k] =  snap_strength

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

    This mask is then used by:
      - eval_symbolic_selected
      - post_training_analysis
      - visualizer
    to reflect the *frozen* architecture LBFGS optimizes.

    If you don't want to freeze edges for LBFGS, simply don't call this.
    """
    import numpy as _np
    for bi, block in enumerate(model.blocks):
        E = block.edges_per_unit
        J = block.hidden_units
        device = block.proj_w.device

        if E <= 0 or J <= 0:
            # degenerate case; skip
            continue

        # allocate mask [J, E]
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

            confs = _np.array(confs, dtype=float)
            e_star = int(_np.argmax(confs))
            mask[uj, e_star] = 1.0

        # attach mask to block (no grad, used only for reading)
        block.edge_mask = mask



def report_architecture_for_lbfgs(model, unit_alive_threshold: float = 0.5):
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

                # check edge_mask if it exists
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

            log_print(
                f"  block {bi} unit {uj:02d}: {active_edges} - UNIT {status}"
            )

def snapshot_soft_gates(model):
    with torch.no_grad():
        for b in model.blocks:
            for phi in b.phi:
                if hasattr(phi, "gates") and phi.gates is not None:
                    phi.gates_soft = phi.gates.detach().clone()
            if hasattr(b, "unit_logit") and b.unit_logit is not None:
                b.unit_logit_soft = b.unit_logit.detach().clone()
