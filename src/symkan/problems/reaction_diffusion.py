"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.problems.reaction_diffusion
Description: Inverse 1D steady reaction-diffusion problem
    D u_xx + kappa tanh(u) = f(x)   on [-L, L],   u_true = sin^3(omega x),
where the reaction coefficient kappa is learned and D stays fixed.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``genData.py``).  The only change is
that ``make_dataset`` resolves ``device=None`` to the package device.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import torch

from symkan.problems.base import Problem, grad, mse_or_zero

__all__ = ["ReactionDiffusionProblem"]


# ==========================================================
# 3) 1D nonlinear reaction-diffusion (inverse problem, 1 output)
# ==========================================================
class ReactionDiffusionProblem(Problem):
    """
    Steady 1D reaction-diffusion equation on x in [-L, L]:

        D * u_xx + kappa * tanh(u) = f(x),    u = u_true at x = -L and x = L.

    Reference solution:  u_true(x) = sin^3(omega x).
    The source f is built from u_true with the TRUE parameters, so that
    u_true solves the equation exactly:

        u_true''(x) = 3 omega^2 sin(omega x) (2 - 3 sin^2(omega x))
        f(x)        = D_true * u_true''(x) + kappa_true * tanh(u_true(x))

    (For omega = 6, D = 0.01, kappa = 0.7 this is the original
     f = 1.08 sin(6x)(2 - 3 sin^2(6x)) + 0.7 tanh(sin^3(6x)).)

    kappa is UNKNOWN and learned (model.inverse_params = [kappa]);
    D is kept fixed at its true value, as in the original example.
    """
    name = "reaction_diffusion"
    in_dim = 1
    out_dim = 1
    input_names = ("x",)
    output_names = ("u",)
    plot_kind = "1d"
    param_names = ("kappa",)

    def __init__(self, true_params=None, inverse_init=(0.1,), domain_half_size=2.0, omega=6.0):
        tp = dict(D=0.01, kappa=0.7)
        if true_params:
            tp.update(true_params)
        self.true_params = tp
        self.inverse_init = list(inverse_init)
        if len(self.inverse_init) != 1:
            raise ValueError("Reaction-diffusion inverse_init must have 1 value: [kappa].")
        self.lo, self.hi = -float(domain_half_size), float(domain_half_size)
        self.omega = float(omega)

    def describe(self):
        return (f"Reaction-diffusion D u_xx + kappa tanh(u) = f on [{self.lo},{self.hi}], "
                f"true params {self.true_params}, learning kappa from init {self.inverse_init}")

    def u_true(self, x_raw):
        return torch.sin(self.omega * x_raw[:, 0:1]) ** 3

    def source_term(self, x_raw):
        """f(x) = D_true u_true'' + kappa_true tanh(u_true), shape [N,1]."""
        w = self.omega
        s = torch.sin(w * x_raw[:, 0:1])
        u_xx = 3.0 * w ** 2 * s * (2.0 - 3.0 * s ** 2)
        return self.true_params["D"] * u_xx + self.true_params["kappa"] * torch.tanh(s ** 3)

    def make_dataset(self, n_colloc, n_bc, n_ic, n_val, n_measu, device=None):
        device = self._resolve_device(device)
        lo, hi = self.lo, self.hi
        eps = 1e-6

        # Collocation points strictly inside the domain
        x_colloc = torch.rand(n_colloc, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)

        # Boundary points at x = lo and x = hi (n_bc split over the two ends)
        n_side = n_bc // 2
        x_bc_lo = torch.full((n_side, 1), lo, device=device, dtype=torch.float32)
        x_bc_hi = torch.full((n_side, 1), hi, device=device, dtype=torch.float32)
        x_bc = torch.cat([x_bc_lo, x_bc_hi], dim=0)
        y_bc = self.u_true(x_bc)

        # No initial condition (steady problem)
        x_ic = torch.empty(0, 1, device=device)
        y_ic = torch.empty(0, 1, device=device)

        # Measurement data in the interior
        x_measu = torch.rand(n_measu, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
        y_measu = self.u_true(x_measu)

        # Validation points
        x_val = torch.rand(n_val, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)
        y_val = self.u_true(x_val)

        return dict(
            x_colloc=x_colloc, f_colloc=self.source_term(x_colloc),
            x_bc=x_bc, y_bc=y_bc,
            x_ic=x_ic, y_ic=y_ic,
            x_val=x_val, y_val=y_val,
            x_measu=x_measu, y_measu=y_measu,
            lo=torch.tensor(lo, device=device), hi=torch.tensor(hi, device=device),
        )

    def pde_losses(self, model, data, device):
        # 1) PDE residual:  r = D u_xx + kappa tanh(u) - f
        x_c = data["x_colloc"].clone().detach().requires_grad_(True)
        u_c, alphas, _, unit_gates = model(x_c)
        u_x = grad(u_c, x_c)[:, 0:1]
        u_xx = grad(u_x, x_c)[:, 0:1]

        kappa = model.inverse_params[0]
        D = self.true_params["D"]           # fixed diffusion coefficient

        residual = D * u_xx + kappa * torch.tanh(u_c) - data["f_colloc"]
        loss_pde = torch.mean(residual ** 2)

        # 2) Boundary loss
        u_bc, _, _, _ = model(data["x_bc"])
        loss_bc = torch.mean((u_bc - data["y_bc"]) ** 2)

        # 3) Initial-condition loss (none for a steady problem)
        loss_ic = mse_or_zero(model, data["x_ic"], data["y_ic"], device)

        # 4) Measurement-data loss
        loss_data = mse_or_zero(model, data["x_measu"], data["y_measu"], device)

        # 5) Curvature placeholder (kept from the original code; training weight is 0)
        curv_loss = torch.mean(u_xx ** 0)

        mse = loss_data
        mse_data = loss_data
        return mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates
