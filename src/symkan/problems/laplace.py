"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.problems.laplace
Description: Forward Laplace / Poisson problem  -Laplacian(u) = f  on the
unit hypercube [0,1]^d with Dirichlet boundary values taken from a
reference solution (optionally with Gaussian noise on two sides).

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``genData.py``).  The only change is
that ``make_dataset`` resolves ``device=None`` to the package device.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import math

import torch

from symkan.problems.base import Problem, grad, mse_or_zero

__all__ = ["LAPLACE_CASES", "LaplaceProblem"]


# ==========================================================
# 1) Laplace / Poisson:   -Laplacian(u) = f   on [0,1]^d  (d >= 2)
# ==========================================================
# Reference solutions and their source terms.  Each entry maps a case
# name to (u_true, f) with u_true(x1, x2) and f(x1, x2) as torch functions.
# The sign convention is  -Laplacian(u) = f.
#
#   "laplace_sin_sinh": the ORIGINAL example.  u is harmonic, so f = 0.
#   "poisson_sin_sin" : a Poisson example with a non-zero source term.
#
# To add your own case, add one line with (u, f) where f = -Laplacian(u).
PI = math.pi
LAPLACE_CASES = {
    "laplace_sin_sinh": (
        lambda x1, x2: torch.sin(PI * x1) * torch.sinh(PI * x2),
        lambda x1, x2: torch.zeros_like(x1),
    ),
    "poisson_sin_sin": (
        lambda x1, x2: torch.sin(PI * x1) * torch.sin(PI * x2),
        lambda x1, x2: 2.0 * PI ** 2 * torch.sin(PI * x1) * torch.sin(PI * x2),
    ),
}


class LaplaceProblem(Problem):
    """
    Steady Laplace/Poisson problem on the unit hypercube [0,1]^in_dim:

        -Laplacian(u)(x) = f(x),      u = u_true on the boundary (Dirichlet).

    The reference solution u_true and the source f depend on the first two
    coordinates only (as in the original code), so the problem can be run
    in in_dim >= 2 dimensions.  Boundary values are taken from u_true;
    Gaussian noise of std `bc_noise_std` is added to the top (x2=1) and
    right (x1=1) boundaries, exactly as in the original example.
    """
    name = "laplace"
    output_names = ("u",)
    plot_kind = "2d"
    param_names = ()          # forward problem: nothing to identify
    inverse_init = []

    def __init__(self, in_dim=2, case="poisson_sin_sin", bc_noise_std=0.01):
        if in_dim < 2:
            raise ValueError("The Laplace/Poisson example needs in_dim >= 2.")
        if case not in LAPLACE_CASES:
            raise ValueError(f"Unknown Laplace case '{case}'. Known: {list(LAPLACE_CASES)}")
        self.in_dim = int(in_dim)
        self.out_dim = 1
        self.input_names = tuple(["x", "y", "z", "t"][:in_dim] + [f"x{i+1}" for i in range(4, in_dim)])
        self.case = case
        self.bc_noise_std = float(bc_noise_std)
        self._u, self._f = LAPLACE_CASES[case]
        self.lo, self.hi = 0.0, 1.0
        self.true_params = {}

    def describe(self):
        return f"Laplace/Poisson -Δu = f on [0,1]^{self.in_dim}, case='{self.case}', bc_noise_std={self.bc_noise_std}"

    def u_true(self, x_raw):
        """Reference solution, shape [N,1]."""
        return self._u(x_raw[:, 0:1], x_raw[:, 1:2])

    def source_term(self, x_raw):
        """Source term f(x) of -Laplacian(u) = f, shape [N,1]."""
        return self._f(x_raw[:, 0:1], x_raw[:, 1:2])

    def make_dataset(self, n_colloc, n_bc, n_ic, n_val, n_measu, device=None):
        device = self._resolve_device(device)
        lo, hi, d = self.lo, self.hi, self.in_dim
        eps = 1e-6

        # Collocation points strictly inside the domain
        x_colloc = torch.rand(n_colloc, d, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)

        # Boundary points: n_bc split over the four sides x2=0, x2=1, x1=0, x1=1
        n_side = n_bc // 4

        def rand_nd(num):
            return torch.rand(num, d, device=device) * (hi - lo) + lo

        bottom = rand_nd(n_side); bottom[:, 1] = 0.0
        top    = rand_nd(n_side); top[:, 1] = 1.0
        left   = rand_nd(n_side); left[:, 0] = 0.0
        right  = rand_nd(n_side); right[:, 0] = 1.0
        u_bottom, u_top, u_left, u_right = (self.u_true(p) for p in (bottom, top, left, right))

        x_bc = torch.cat([bottom, top, left, right], dim=0)
        y_bc = torch.cat([u_bottom, u_top, u_left, u_right], dim=0)

        # Noisy boundary observations (noise only on top and right sides)
        u_top_noise   = u_top   + self.bc_noise_std * torch.randn_like(u_top)
        u_right_noise = u_right + self.bc_noise_std * torch.randn_like(u_right)
        y_bc_noise = torch.cat([u_bottom, u_top_noise, u_left, u_right_noise], dim=0)

        # Optional measurement data inside the domain (not used in the loss here)
        x_measu = torch.rand(n_measu, d, device=device) * (hi - lo) + lo
        y_measu = self.u_true(x_measu)

        # Validation points
        x_val = torch.rand(n_val, d, device=device) * (hi - lo) + lo
        y_val = self.u_true(x_val)

        # No initial condition for a steady problem
        x_ic = torch.empty(0, d, device=device)
        y_ic = torch.empty(0, 1, device=device)

        return dict(
            x_colloc=x_colloc, f_colloc=self.source_term(x_colloc),
            x_bc=x_bc, y_bc=y_bc, y_bc_noise=y_bc_noise,
            x_ic=x_ic, y_ic=y_ic,
            x_val=x_val, y_val=y_val,
            x_measu=x_measu, y_measu=y_measu,
            lo=torch.tensor(lo, device=device), hi=torch.tensor(hi, device=device),
        )

    def pde_losses(self, model, data, device):
        # 1) PDE residual:  r = -Laplacian(u) - f
        x_c = data["x_colloc"].clone().detach().requires_grad_(True)
        u_c, alphas, _, unit_gates = model(x_c)
        grad_u = grad(u_c, x_c)                         # [N, in_dim]
        lap = 0.0
        for k in range(x_c.shape[1]):
            u_xk = grad_u[:, k:k + 1]
            lap = lap + grad(u_xk, x_c)[:, k:k + 1]     # u_{x_k x_k}
        residual = -lap - data["f_colloc"]
        loss_pde = torch.mean(residual ** 2)

        # 2) Boundary loss against the (noisy) boundary values
        u_bc, _, _, _ = model(data["x_bc"])
        loss_bc = torch.mean((u_bc - data["y_bc_noise"]) ** 2)

        # 3) Initial-condition loss (none for a steady problem)
        loss_ic = mse_or_zero(model, data["x_ic"], data["y_ic"], device)

        # 4) No measurement-data term in this forward problem
        mse = torch.tensor(0.0, device=device)
        mse_data = torch.tensor(0.0, device=device)

        # 5) Curvature placeholder (kept from the original code; training weight is 0)
        curv_loss = torch.mean(lap ** 0)

        return mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates

