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


# ==========================================================
# Regression: multi-dimensional f(x,y,z,t,...)
# ==========================================================

def f_true(x_raw,in_dim):
    """Ground-truth function on RAW x in [lo,hi].

    Notes
    -----
    x_raw may be either 1D or multi-dimensional. By default we treat the
    first input column as the scalar 'x' used in this demo target. You
    can modify this function to build any scalar target f(x,y,...) you
    like, as long as it returns shape [N,1].
    """
    if in_dim == 1:
        x = x_raw[..., 0:1]
        f_true_data =  x * x #  lib=("x2","id","sin","cos","exp")
        
    elif in_dim == 2:
        x = x_raw[..., 0:1]
        y = x_raw[..., 1:2]
        f_true_data =  torch.sin(3.0 * x) / (1 + x * x) + 0.4 * torch.cos(5.0 * x) # or any function you want
        
    elif in_dim == 3:
        x = x_raw[..., 0:1]
        y = x_raw[..., 1:2]
        z = x_raw[..., 2:3]
        f_true_data =  z * torch.exp(-x) * torch.sin(2.0 * y)
    elif in_dim == 4:
        x = x_raw[..., 0:1]
        y = x_raw[..., 1:2]
        z = x_raw[..., 2:3]
        t = x_raw[..., 3:4]
        f_true_data = x*y*z*t # or any function you want
        
    else:
        log_print(f"check your input data")
    
    #return torch.exp(-x) * torch.sin(2.0 * x)
    #return torch.sin(3.0 * x) / (1 + x * x) + 0.4 * torch.cos(5.0 * x)  # lib=("x2","id","sin","cos","exp")
    #return x * x # lib=("x2","id","sin","cos","exp")
    return f_true_data


def make_dataset(in_dim: int = 1, n_train=256, n_val=512, x_range=(0.0, 3.0), noise_std=0.0, device=DEVICE):
    lo, hi = x_range
    # sample raw inputs in [lo,hi] for each dimension
    x_train_raw = torch.rand(n_train, in_dim, device=device) * (hi - lo) + lo
    y_train = f_true(x_train_raw,in_dim)
    if noise_std > 0:
        y_train = y_train + noise_std * torch.randn_like(y_train)

    # validation inputs: 1D grid broadcast to all input dims
    x_val_base = torch.linspace(lo, hi, n_val, device=device).reshape(-1, 1)
    if in_dim == 1:
        x_val_raw = x_val_base
    else:
        x_val_raw = x_val_base.repeat(1, in_dim)
    y_val = f_true(x_val_raw,in_dim)

    # scale inputs fed to the network (per-dimension in [lo,hi])
    x_train = to_minus1_1(x_train_raw, lo, hi)
    x_val   = to_minus1_1(x_val_raw,   lo, hi)
    return x_train, y_train, x_val, y_val, x_train_raw, x_val_raw




# ==========================================================
# PDE: 1D nonlinear RD (Du_xx + k tanh(u) = f) on (-6,6)
# Ground truth: u(x) = sin^3(6x)
# ==========================================================


domain_size = 2.0  # we need this for nondimensionalizing

def u_true_pde_nd(x_raw: torch.Tensor) -> torch.Tensor:
    """
    Ground-truth solution for the 1D RD problem: no diometion

        u(x) = sin^3(6 * M * x_bar),  M = domain_size

    x_raw = x_bar: [..., 1] tensor of physical coordinates in R. between -1, and 1
    """
    # x = domain_size * x_raw[:, 0:1]
    x = x_raw[:, 0:1]   
    return torch.sin(6.0 * x) ** 3


def make_pde_dataset(
    in_dim: int = 1,
    n_colloc: int = 1000,
    n_bc: int = 100,
    n_ic: int = 0,
    n_val: int = 200,
    n_measu_data: int = 20,
    device: torch.device = DEVICE,
):
    """
    PDE dataset for the 1D RD problem with no dimention:

        D/M^2 u_xx + k tanh(u) = f(x),   x ∈ (-1, 1),  M = domain size

    Ground truth: u(x) = sin^3(6 * M * x)

    Returns a dict with the same keys style as make_pde_dataset_laplace,
    plus (x_data, x_data_raw, y_data) for the extra measurement points.
    """

    # physical domain
    # lo, hi = -1 , 1 
    lo, hi = -domain_size , domain_size       
    eps = 1e-6

    # ------------ collocation points (interior) ------------
    x_colloc_raw = (
        torch.rand(n_colloc, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
    )  # in (lo, hi)
    # x_colloc = to_minus1_1(x_colloc_raw, lo, hi)
    x_colloc = x_colloc_raw   

    # ------------ boundary points (x = lo and x = hi) ------------
    n_side = n_bc // 2

    # x = lo
    x_bc_lo_raw = torch.full((n_side, 1), lo, device=device, dtype=torch.float32)  
    y_bc_lo = u_true_pde_nd(x_bc_lo_raw)

    # x = hi
    x_bc_hi_raw = torch.full((n_side, 1), hi, device=device, dtype=torch.float32)  
    y_bc_hi = u_true_pde_nd(x_bc_hi_raw)

    x_bc_raw = torch.cat([x_bc_lo_raw, x_bc_hi_raw], dim=0)
    y_bc = torch.cat([y_bc_lo, y_bc_hi], dim=0)
    # x_bc = to_minus1_1(x_bc_raw, lo, hi)
    x_bc = x_bc_raw      

    # ------------ initial condition (none; steady) ------------
    x_ic_raw = torch.empty(0, 1, device=device)
    y_ic = torch.empty(0, 1, device=device)
    x_ic = x_ic_raw.clone()

    # ------------ measurement data points in the interior ------------
    x_measu_raw = (
        torch.rand( n_measu_data, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
    )
    y_measu = u_true_pde_nd(x_measu_raw)
    # x_measu = to_minus1_1(x_measu_raw, lo, hi)
    x_measu = x_measu_raw   

    # ------------ validation points ------------
    x_val_raw = (
        torch.rand(n_val, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
    )
    y_val = u_true_pde_nd(x_val_raw)
    # x_val = to_minus1_1(x_val_raw, lo, hi) 
    x_val = x_val_raw    

    return dict(
        # collocation
        x_colloc=x_colloc,
        x_colloc_raw=x_colloc_raw,
        # boundary
        x_bc=x_bc,
        x_bc_raw=x_bc_raw,
        y_bc=y_bc,
        # initial condition (unused for this steady RD problem)
        x_ic=x_ic,
        x_ic_raw=x_ic_raw,
        y_ic=y_ic,
        # validation
        x_val=x_val,
        x_val_raw=x_val_raw,
        y_val=y_val,
        # measurement data for inverse problem
        x_measu=x_measu,
        x_measu_raw=x_measu_raw,
        y_measu=y_measu,
        # store domain for convenience (if needed later)
        lo=torch.tensor(lo, device=device, dtype=torch.float32), 
        hi=torch.tensor(hi, device=device, dtype=torch.float32), 
    )



def do_pde_autodiff(model,pde_data,device):
    """
    Auto-diff block for the 1D inverse RD problem:

        D u_xx + kappa * tanh(u) = f    on (-6, 6)

    Unknowns:
        - u(x) represented by the network
        - kappa (model.kappa_param)
        - f is given

    pde_data: dict from make_pde_dataset_rd_1d
    device  : torch.device

    Returns:
        mse         : main loss used by outer training loop
                      (PDE loss + w_data * data loss)
        mse_data    : data-only loss (for logging)
        loss_pde    : PDE residual loss
        loss_bc     : boundary loss
        loss_ic     : IC loss (0 for this problem)
        alphas      : from model(x_c)
        unit_gates  : from model(x_c)
    """
    Diff_c: float = 0.01
    kappa_truth :float = 0.7



    # --- domain bounds (optional, but stored above) ---
    lo = float(pde_data["lo"].item()) if "lo" in pde_data else -1
    hi = float(pde_data["hi"].item()) if "hi" in pde_data else  1

    # -----------------------------
    # 1) PDE residual (collocation)
    # -----------------------------
    
    x_c_raw = pde_data["x_colloc_raw"].clone().detach().to(torch.float32).requires_grad_(True) 
    # x_c = to_minus1_1(x_c_raw, lo, hi)
    x_c = x_c_raw    

    u_c, alphas, _, unit_gates = model(x_c)

    grad_u = torch.autograd.grad(
        u_c,
        x_c_raw,
        grad_outputs=torch.ones_like(u_c),
        create_graph=True,
        retain_graph=True,
    )[0]  # [N, 1]

    # 1D: second derivative w.r.t x
    u_x = grad_u[:, 0:1]
    grad2 = torch.autograd.grad(
        u_x,
        x_c_raw,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True,
    )[0]
    u_xx = grad2[:, 0:1]

    # trainable PDE parameters

    kappa = model.inverse_params[0]

    # PDE residual: D/M^2 u_xx + kappa * tanh(u) - f(M*x_bar) = 0
    
    # x_raw = domain_size * x_c_raw[:,0:1]   # shape [N,1]
    x_raw = x_c_raw[:,0:1]   # shape [N,1]   
    f_c = (1.08 * torch.sin(6*x_raw) * (2 - 3*torch.sin(6*x_raw)**2) + 0.7 * torch.tanh(torch.sin(6*x_raw)**3))
    
    # r_int = 1 * ((Diff_c  * u_xx / (domain_size**2 )) + (kappa * torch.tanh(u_c))) - f_c
    r_int = 1 * ((Diff_c  * u_xx) + (kappa * torch.tanh(u_c))) - f_c   
    loss_pde = torch.mean(r_int**2)

    # -----------------------------
    # 2) Boundary loss
    # -----------------------------
    x_bc = pde_data["x_bc"]
    y_bc = pde_data["y_bc"]
    u_bc, _, _, _ = model(x_bc)
    loss_bc = torch.mean((u_bc - y_bc)**2)

    # -----------------------------
    # 3) IC loss (none here)
    # -----------------------------
    x_ic = pde_data["x_ic"]
    y_ic = pde_data["y_ic"]
    if x_ic.numel() > 0:
        u_ic, _, _, _ = model(x_ic)
        loss_ic = torch.mean((u_ic - y_ic)**2)
    else:
        loss_ic = torch.tensor(0.0, device=device)

    # -----------------------------
    # 4) Data loss ( measurement points)
    # -----------------------------

    x_data = pde_data["x_measu"]
    y_data = pde_data["y_measu"]
    if x_data.numel() > 0:
        u_data, _, _, _ = model(x_data)
        loss_data = torch.mean((u_data - y_data)**2)
    else:
        loss_data = torch.tensor(0.0, device=device)

    # main "mse" (used in your outer loop) combines PDE + data;
    # you can tune w_data if you want to emphasize PDE vs data.
    mse = loss_data
    mse_data = loss_data

    # -----------------------------
    # 5)  curvature loss (always positive) if needed
    # -----------------------------
    curv_loss = torch.mean(u_xx**0) #### we don't use it here in r-d equation
    

    return mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates
