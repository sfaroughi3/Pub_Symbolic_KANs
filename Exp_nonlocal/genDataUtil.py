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

# generating data

import os, math, time, json, csv
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------- Device & run dir --------------------
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
torch.set_default_dtype(torch.float32)

LOG_PATH = None

def set_log_path_data(path):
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
# Scaling helpers (same as before)
# ==========================================================
def to_minus1_1(x_raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 2.0 * (x_raw - lo) / (hi - lo) - 1.0


def from_minus1_1(x_net: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 0.5 * (x_net + 1.0) * (hi - lo) + lo



# ===============================================================
# PDE: IDE  du/dx + u - lambda * H = 0
# with   u = H +  dH/dx
# and Memory-Aware Loss term
# ===============================================================
lambda_param = 1.0
VS = 10.0

def u_true_pde_nd(x_raw: torch.Tensor):
    """
    Exact analytical solution (U, H) for the IDE using pure torch ops.
    """

    # Ensure float32 for consistency
    x = x_raw.to(torch.float32)

    # λ as tensor (broadcast-friendly)
    lam = torch.tensor(lambda_param, dtype=torch.float32, device=x.device)

    # H(x) = e^{-x} * sinh( sqrt(λ) x ) / sqrt(λ)
    sqrt_lam = torch.sqrt(lam)
    exp_part = torch.exp(-x)
    H_star = exp_part * torch.sinh(sqrt_lam * x) / sqrt_lam

    # U(x) = e^{-x} * cosh( sqrt(λ) x )
    U_star = exp_part * torch.cosh(sqrt_lam * x)

    # Output shape (N, 2): [U, H]
    return torch.cat([U_star, H_star], dim=1)


def make_pde_dataset(
    in_dim: int,
    n_colloc: int = 1000,
    n_bc: int = 800,
    n_val: int = 800,
    n_ic: int = 0,
    n_measu_data: int = 0,
    device: torch.device = DEVICE,
):
    """
    Generate dataset for 1D IDE problem on domain x ∈ [0,1].

    Collocation points: interior grid
    Initial condition: u(0) = 1
    Optional: H(0) = 0

    NOTE:
    - This dataset replaces the Laplace PDE dataset.
    """

    lo, hi = 0.0, 1.0

    # ---- interior collocation points ----
    # Generate n_colloc interior domain points uniformly in [0, 1]
    eps = 1e-6
    x_colloc_raw = VS * (
        torch.rand(n_colloc, in_dim, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
    )
    x_colloc = x_colloc_raw
    
    # ------------ measurement data points in the interior ------------
    x_measu_raw = VS * torch.rand( n_measu_data, in_dim, device=device) * (hi - lo) + lo
    y_measu = u_true_pde_nd(x_measu_raw)   ##### be careful it is N * 2 = (u, Du)
    x_measu = x_measu_raw
    
    # ------------ validation in the domain ------------
    x_val_raw = VS * torch.rand(n_val, in_dim, device=device) * (hi - lo) + lo
    y_val = u_true_pde_nd(x_val_raw)   ##### be careful it is N * 2 = (u, Du)
    x_val = x_val_raw

    # ---- initial condition at x=0 ----
    n_ic =1
    x_ic_raw = torch.zeros(n_ic, 1, device=device)
    x_ic = x_ic_raw
    y_ic = torch.ones(n_ic, 1, device=device)   # u(0) = 1

    # ------------ boundary points ------------
    x_bc_raw = torch.empty(n_bc, in_dim, device=device)
    y_bc = torch.empty(0, 1, device=device)
    x_bc = x_bc_raw.clone()

    return dict(
        x_colloc=x_colloc,
        x_colloc_raw=x_colloc_raw,
        x_bc=x_bc,
        x_bc_raw=x_bc_raw,
        y_bc=y_bc,
        x_ic=x_ic,
        x_ic_raw=x_ic_raw,
        y_ic=y_ic,
        x_val=x_val,
        x_val_raw=x_val_raw,
        y_val=y_val,
        # measurement data for inverse problem
        x_measu=x_measu,
        x_measu_raw=x_measu_raw,
        y_measu=y_measu,
        # store domain for convenience (if needed later)
        lo=torch.tensor(lo, device=device),
        hi=torch.tensor(hi, device=device),
    )


def do_pde_autodiff(model, pde_data, device):
    """
    Compute losses for the IDE problem:

        du/dx + u - λ H = 0

    where:
        u = H + H_x

    """
    
    # ----------------------------------------------------------
    # Collocation points for PDE residual
    # ----------------------------------------------------------
    x_raw = pde_data["x_colloc"].clone().detach().requires_grad_(True)

    # Forward pass: model outputs H(x)
    # We assume model(x) returns: H, alphas, extra, gates  (like your original code)
    H, alphas, _, unit_gates = model(x_raw)   # H: (N,1)

    # ---- compute dH/dx ----
    dHdx = torch.autograd.grad(
        H,
        x_raw,
        grad_outputs=torch.ones_like(H),
        create_graph=True,
        retain_graph=True
    )[0]   # shape (N,1)

    # ---- compute u = H + H_x ----
    u = H + dHdx 

    # ---- compute du/dx ----
    dudx = torch.autograd.grad(
        u,
        x_raw,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    # ----------------------------------------------------------
    # PDE residual:   du/dx + u - λ H = 0
    # ----------------------------------------------------------
    residual = (dudx) + u - lambda_param * H
    loss_pde = torch.mean(residual**2)

    # ----------------------------------------------------------
    # Initial conditions at x=0
    # ----------------------------------------------------------
    x_ic = pde_data["x_ic"].clone().detach().requires_grad_(True)
    y_ic_u = pde_data["y_ic"]
    y_ic_h = torch.zeros(y_ic_u.shape[0], y_ic_u.shape[1], device=device)

    # compute u(0)
    H0, _, _, _ = model(x_ic)
    dHdx0 = torch.autograd.grad(
        H0,
        x_ic,
        grad_outputs=torch.ones_like(H0),
        create_graph=True,
        retain_graph=True
    )[0]
    u0 = H0 + dHdx0

    loss_ic_u = torch.mean((u0 - y_ic_u)**2)
    loss_ic_h = torch.mean((H0 - y_ic_h)**2)
    loss_ic = loss_ic_u + loss_ic_h
    
    
    #loss_bc = torch.tensor(0.0, device=device) 
    
    # ----------------------------------------------------------
    # Memory-aware loss
    # ----------------------------------------------------------
    # ---- Gauss–Legendre nodes and weights on [-1,1]
    
    x_leg, w_leg = np.polynomial.legendre.leggauss(1000)
    # map to [0,1]
    x_leg = 0.5 * (x_leg + 1.0)
    w_leg = 0.5 * w_leg
    # move to torch
    x_quad = VS * torch.tensor(x_leg, dtype=torch.float32, device=device).view(-1, 1)
    x_quad.requires_grad_(True)
    w_quad = torch.tensor(w_leg, dtype=torch.float32, device=device).view(1, -1)  # (1,N)

    # network predictions
    H_quad, _, _, _ = model(x_quad)    # (N,1)
    dHdx_quad = torch.autograd.grad(
        H_quad,
        x_quad,
        grad_outputs=torch.ones_like(H_quad),
        create_graph=True,
        retain_graph=True
    )[0]
    u_quad = H_quad + dHdx_quad
    H_quad = H_quad.view(-1)
    u_quad = u_quad.view(-1)

    # Build kernel matrix K[n,j] for Gauss nodes
    Xj = x_quad.view(1, -1)     # (1,N)
    Xn = x_quad.view(-1, 1)     # (N,1)
    mask = (Xj <= Xn).float()   # lower-triangular mask
    diff = (Xj - Xn) * mask
    K = torch.exp(diff) * mask   # (N,N)

    # apply Gauss weights (broadcast along rows)
    W = w_quad * mask   # (N,N)

    # integral: VS * sum_j W[n,j] * K[n,j] * u_j
    u_vec = u_quad.view(1, -1)        # (1,N)
    integrand = W * K * u_vec         # (N,N)
    KAN_from_u = VS * torch.sum(integrand, dim=1)  # (N,)
    loss_memory = torch.mean((KAN_from_u - H_quad)**2)
    
    # ----------------------------------------------------------
    # other loss
    # ----------------------------------------------------------

    # no data loss
    mse = torch.tensor(0.0, device=device)
    mse_data = torch.tensor(0.0, device=device)
    curv_loss = torch.tensor(0.0, device=device)

    # return mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates
    return mse, mse_data, loss_pde, loss_memory, loss_ic, curv_loss, alphas, unit_gates

