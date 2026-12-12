"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.problems.base
Description: The common ``Problem`` interface that the trainer, the plots
and the experiment runner rely on, plus the two autograd helpers shared by
all problem definitions (``grad`` and ``mse_or_zero``).

Every concrete problem (see ``laplace.py``, ``van_der_pol.py``,
``reaction_diffusion.py``) keeps its OWN mathematics:
  - governing equation / dynamical system        -> pde_losses()
  - source term, boundary and initial conditions  -> make_dataset(), pde_losses()
  - true / reference solution                     -> u_true()
  - number of inputs / outputs                    -> in_dim, out_dim
  - unknown parameters and their initial values   -> inverse_init

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``genData.py``).

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from symkan.utils.device import get_device

__all__ = ["grad", "mse_or_zero", "Problem"]


# ==========================================================
# Small helpers shared by all problems
# ==========================================================
def grad(y, x):
    """d(y)/d(x) for a scalar-per-sample y (shape [N,1]) with autograd."""
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def mse_or_zero(model, x, y, device):
    """Mean-squared error of model(x) against y, or 0 if x is empty."""
    if x is not None and x.numel() > 0:
        u, _, _, _ = model(x)
        return torch.mean((u - y) ** 2)
    return torch.tensor(0.0, device=device)



# ==========================================================
# Common interface
# ==========================================================
class Problem:
    """
    Base class: the interface that the trainer, the plots and the
    experiment runner use.

    Attributes (set by each subclass)
    ---------------------------------
    name              : short name used in file names
    in_dim, out_dim   : number of network inputs / outputs
    input_names       : names of the inputs, e.g. ("x", "y") or ("t",)
    output_names      : names of the outputs, e.g. ("u",) or ("x", "y")
    plot_kind         : "2d", "1d" or "vdp" (which solution plot is made)
    param_names       : names of the UNKNOWN parameters learned by the model
    inverse_init      : their initial values (list, same length)
    true_params       : dict of the true parameter values (for reporting only)

    Methods (implemented by each subclass)
    --------------------------------------
    u_true(x_raw)                                  -> [N, out_dim] reference solution
    make_dataset(n_colloc, n_bc, n_ic, n_val, n_measu, device) -> dict of tensors
    pde_losses(model, data, device)                -> 8-tuple used by the trainer

    The network always receives RAW (physical) coordinates; no input
    scaling is applied (this is how all three original examples work).
    """

    name: str = "problem"
    in_dim: int = 1
    out_dim: int = 1
    input_names: Tuple[str, ...] = ("x",)
    output_names: Tuple[str, ...] = ("u",)
    plot_kind: str = "1d"
    param_names: Tuple[str, ...] = ()
    inverse_init: List[float] = []
    true_params: Dict[str, float] = {}

    @property
    def num_inverse_params(self) -> int:
        return len(self.param_names)

    def u_true(self, x_raw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def make_dataset(self, n_colloc: int, n_bc: int, n_ic: int, n_val: int, n_measu: int,
                     device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        """Generate all sample points; ``device=None`` means the package device."""
        raise NotImplementedError

    def pde_losses(self, model, data: Dict[str, torch.Tensor], device: torch.device):
        """
        Returns (mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates):
          mse, mse_data : measurement-data loss (0 when there is no data)
          loss_pde      : PDE / ODE residual loss on the collocation points
          loss_bc       : boundary-condition loss
          loss_ic       : initial-condition loss
          curv_loss     : curvature term (kept from the original code; weight 0 in training)
          alphas, unit_gates : outputs of model(x_colloc) used by the selection penalties
        """
        raise NotImplementedError

    def describe(self) -> str:
        """One-line description written to the log."""
        return self.name

    @staticmethod
    def _resolve_device(device: Optional[torch.device]) -> torch.device:
        """Default-argument helper: ``None`` -> the package device."""
        return get_device() if device is None else device
