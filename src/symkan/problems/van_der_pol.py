"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.problems.van_der_pol
Description: Inverse Van der Pol oscillator problem.  The network outputs
[x(t), y(t)] and the parameters a, mu, c of
    dx/dt = a y,   dy/dt = mu (1 - x^b) y - c x
are learned from measurements of a reference solution computed with
scipy's ``solve_ivp``; the exponent b stays fixed.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``genData.py``).  The only changes are
that ``reference_solution``/``make_dataset`` resolve ``device=None`` to the
package device.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import interpolate
from scipy.integrate import solve_ivp

from symkan.problems.base import Problem, grad, mse_or_zero
from symkan.utils.logging import log_print

__all__ = ["VanDerPolProblem"]


# ==========================================================
# 2) Van der Pol oscillator (inverse problem, 2 outputs)
# ==========================================================
class VanDerPolProblem(Problem):
    """
    Van der Pol oscillator on t in [0, t_final]:

        dx/dt = a*y
        dy/dt = mu*(1 - x^b)*y - c*x,      x(0) = x0, y(0) = y0

    The network outputs [x(t), y(t)].  The parameters a, mu and c are
    UNKNOWN and learned (model.inverse_params = [a, mu, c]); the exponent
    b is kept FIXED at its true value, as in the original example.
    The reference solution comes from scipy's solve_ivp with the true
    parameters; measurement data are sampled from it.
    """
    name = "van_der_pol"
    in_dim = 1
    out_dim = 2
    input_names = ("t",)
    output_names = ("x", "y")
    plot_kind = "vdp"
    param_names = ("a", "mu", "c")

    def __init__(self, true_params=None, inverse_init=(0.5, 0.05, 0.5),
                 x0=0.0, y0=-1.0, t_final=50.0, dt=0.01):
        tp = dict(a=1.0, mu=0.01, b=2.15, c=1.0)
        if true_params:
            tp.update(true_params)
        self.true_params = tp
        self.inverse_init = list(inverse_init)
        if len(self.inverse_init) != 3:
            raise ValueError("Van der Pol inverse_init must have 3 values: [a, mu, c].")
        self.x0, self.y0 = float(x0), float(y0)
        self.lo, self.hi = 0.0, float(t_final)
        self.dt = float(dt)
        self._reference = None   # (t_points, solution) cache, filled on first use

    def describe(self):
        return (f"Van der Pol on t in [0,{self.hi}], true params {self.true_params}, "
                f"learning {self.param_names} from init {self.inverse_init}")

    # ---- reference solution from an ODE solver ----
    def reference_solution(self, device=None):
        """Solve the ODE with the true parameters on a grid with step dt."""
        device = self._resolve_device(device)
        if self._reference is not None:
            return self._reference
        a, mu, b, c = (self.true_params[k] for k in ("a", "mu", "b", "c"))
        t_np = np.arange(0.0, self.hi + self.dt, self.dt)
        if t_np[-1] > self.hi:
            t_np = t_np[:-1]

        def vdp_system(t, state):
            x, y = state
            x_power = np.sign(x) * (abs(x) ** b)   # signed power for fractional b
            return [a * y, mu * (1 - x_power) * y - c * x]

        sol = solve_ivp(vdp_system, [0.0, self.hi], [self.x0, self.y0],
                        t_eval=t_np, method="RK45", rtol=1e-8, atol=1e-10)
        solution_np = np.column_stack([sol.y[0], sol.y[1]])
        t_points = torch.tensor(t_np, dtype=torch.float32, device=device).reshape(-1, 1)
        solution = torch.tensor(solution_np, dtype=torch.float32, device=device)
        self._reference = (t_points, solution)
        return self._reference

    def u_true(self, x_raw):
        """[x(t), y(t)] at arbitrary times by cubic interpolation of the reference solution."""
        t_points, solution = self.reference_solution(device=x_raw.device)
        t_np = t_points.cpu().numpy().flatten()
        q = x_raw.detach().cpu().numpy().flatten()
        cols = []
        for k in range(2):
            f = interpolate.interp1d(t_np, solution[:, k].cpu().numpy(), kind="cubic",
                                     bounds_error=False, fill_value="extrapolate")
            cols.append(f(q))
        return torch.tensor(np.column_stack(cols), dtype=torch.float32, device=x_raw.device)

    def make_dataset(self, n_colloc, n_bc, n_ic, n_val, n_measu, device=None):
        device = self._resolve_device(device)
        lo, hi = self.lo, self.hi
        eps = 1e-6

        # Collocation (interior time points)
        x_colloc = torch.rand(n_colloc, 1, device=device) * (hi - lo - 2.0 * eps) + (lo + eps)

        # Initial condition at t = 0 (always one point; n_ic is not used here)
        x_ic = torch.tensor([[0.0]], device=device, dtype=torch.float32)
        y_ic = torch.tensor([[self.x0, self.y0]], device=device, dtype=torch.float32)

        # No boundary points for a time-domain problem (n_bc is not used here)
        x_bc = torch.empty(0, 1, device=device)
        y_bc = torch.empty(0, 2, device=device)

        # Measurement data: random samples of the reference solution
        t_points, solution = self.reference_solution(device=device)
        idx_measu = torch.randperm(len(t_points))[:n_measu].sort().values
        x_measu = t_points[idx_measu]
        y_measu = solution[idx_measu]

        # Validation: evenly spaced samples of the reference solution
        if n_val > len(t_points):
            log_print(f"Warning: n_val reduced to {len(t_points)} (total available points)")
            n_val = len(t_points)
        idx_val = torch.linspace(0, len(t_points) - 1, n_val).long()
        x_val = t_points[idx_val]
        y_val = solution[idx_val]

        return dict(
            x_colloc=x_colloc,
            x_bc=x_bc, y_bc=y_bc,
            x_ic=x_ic, y_ic=y_ic,
            x_val=x_val, y_val=y_val,
            x_measu=x_measu, y_measu=y_measu,
            lo=torch.tensor(lo, device=device), hi=torch.tensor(hi, device=device),
        )

    def pde_losses(self, model, data, device):
        # 1) ODE residuals on the collocation points
        t_c = data["x_colloc"].clone().detach().requires_grad_(True)
        u_c, alphas, _, unit_gates = model(t_c)
        x_pred, y_pred = u_c[:, 0:1], u_c[:, 1:2]

        a  = model.inverse_params[0]
        mu = model.inverse_params[1]
        c  = model.inverse_params[2]
        b  = self.true_params["b"]          # fixed exponent

        dx_dt = grad(x_pred, t_c)
        dy_dt = grad(y_pred, t_c)
        d2x_dt2 = grad(dx_dt, t_c)          # only used by the curvature term

        x_power = torch.sign(x_pred) * (torch.abs(x_pred) ** b)   # signed power for fractional b
        residual1 = dx_dt - a * y_pred
        residual2 = dy_dt - (mu * (1 - x_power) * y_pred - c * x_pred)
        loss_pde = torch.mean(residual1 ** 2 + residual2 ** 2)

        # 2) Boundary loss (no boundary points here)
        loss_bc = mse_or_zero(model, data["x_bc"], data["y_bc"], device)

        # 3) Initial-condition loss
        loss_ic = mse_or_zero(model, data["x_ic"], data["y_ic"], device)

        # 4) Measurement-data loss
        loss_data = mse_or_zero(model, data["x_measu"], data["y_measu"], device)

        # 5) Curvature term (kept from the original code; training weight is 0)
        curv_loss = torch.mean(d2x_dt2 ** 2)

        mse = loss_data
        mse_data = loss_data
        return mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates

