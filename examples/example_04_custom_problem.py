"""
Example 4 - Adding your own problem
===================================

What it demonstrates
    How to define a NEW problem without editing the package: subclass
    ``symkan.problems.Problem``, register it, and run it with a hand-built
    ``ExperimentConfig``.  The example is a 1D forward Poisson problem

        -u_xx = pi^2 sin(pi x)   on [0, 1],   u(0) = u(1) = 0,

    whose exact solution is u = sin(pi x).  (This problem is NOT part of the
    paper; it is only a small template that exercises the interface.)

Inputs / configuration
    No input files.  The configuration is built explicitly below so that
    every section is visible.

Outputs
    results/poisson_1d/run_<timestamp>_seed<seed>/ with the common files and
    the 1D solution plot (plot_kind = "1d").

How to run
    python examples/example_04_custom_problem.py

Which parameters can be modified safely
    Everything in the "Safe to modify" block and the sizes in ``DataConfig``
    / ``ModelConfig``.  The method's internal settings (``AdvancedConfig``)
    are left at the paper's values.
"""

import math

import torch

from symkan import (
    DataConfig,
    ExperimentConfig,
    LossWeights,
    ModelConfig,
    Problem,
    TrainingConfig,
    register_problem,
    run_seeds,
)
from symkan.problems import grad, mse_or_zero


class Poisson1DProblem(Problem):
    """-u_xx = f on [0,1] with Dirichlet boundaries, f = pi^2 sin(pi x)."""

    name = "poisson_1d"
    in_dim = 1
    out_dim = 1
    input_names = ("x",)
    output_names = ("u",)
    plot_kind = "1d"          # use the 1D "u and error" plot
    param_names = ()          # forward problem: nothing to identify
    inverse_init = []

    def __init__(self):
        self.lo, self.hi = 0.0, 1.0
        self.true_params = {}

    def describe(self):
        return "1D Poisson -u_xx = pi^2 sin(pi x) on [0,1] (custom example)"

    def u_true(self, x_raw):
        return torch.sin(math.pi * x_raw[:, 0:1])

    def source_term(self, x_raw):
        return math.pi ** 2 * torch.sin(math.pi * x_raw[:, 0:1])

    def make_dataset(self, n_colloc, n_bc, n_ic, n_val, n_measu, device=None):
        device = self._resolve_device(device)
        lo, hi = self.lo, self.hi
        x_colloc = torch.rand(n_colloc, 1, device=device) * (hi - lo) + lo
        n_side = max(1, n_bc // 2)
        x_bc = torch.cat([torch.full((n_side, 1), lo, device=device), torch.full((n_side, 1), hi, device=device)])
        x_val = torch.rand(n_val, 1, device=device) * (hi - lo) + lo
        x_measu = torch.rand(n_measu, 1, device=device) * (hi - lo) + lo
        return dict(
            x_colloc=x_colloc, f_colloc=self.source_term(x_colloc),
            x_bc=x_bc, y_bc=self.u_true(x_bc),
            x_ic=torch.empty(0, 1, device=device), y_ic=torch.empty(0, 1, device=device),
            x_val=x_val, y_val=self.u_true(x_val),
            x_measu=x_measu, y_measu=self.u_true(x_measu),
            lo=torch.tensor(lo, device=device), hi=torch.tensor(hi, device=device),
        )

    def pde_losses(self, model, data, device):
        # residual r = -u_xx - f on the collocation points
        x_c = data["x_colloc"].clone().detach().requires_grad_(True)
        u_c, alphas, _, unit_gates = model(x_c)
        u_x = grad(u_c, x_c)[:, 0:1]
        u_xx = grad(u_x, x_c)[:, 0:1]
        loss_pde = torch.mean((-u_xx - data["f_colloc"]) ** 2)
        # boundary values
        u_bc, _, _, _ = model(data["x_bc"])
        loss_bc = torch.mean((u_bc - data["y_bc"]) ** 2)
        loss_ic = mse_or_zero(model, data["x_ic"], data["y_ic"], device)
        loss_data = mse_or_zero(model, data["x_measu"], data["y_measu"], device)
        curv_loss = torch.mean(u_xx ** 0)          # placeholder, weight 0 (as in the built-in problems)
        return loss_data, loss_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates


# Make the problem available under a name (once per process).
register_problem("poisson_1d", Poisson1DProblem)

# ----------------------------------------------------------------------------
# Safe to modify
# ----------------------------------------------------------------------------
cfg = ExperimentConfig(
    example="poisson_1d",
    problem={},                                   # Poisson1DProblem takes no arguments
    data=DataConfig(n_colloc=2000, n_bc=10, n_ic=0, n_measu=0, n_val=256),
    model=ModelConfig(lib=("sin", "cos", "x"), hidden_units=4, edges_per_unit=3, num_blocks=2),
    loss_weights=LossWeights(w_pde=0.1, w_bc=1.0, w_data=1.0, w_ic=0.0),
    training=TrainingConfig(epochs=2000, adam_epochs=1800, lbfgs_steps=100, print_every=100, ckpt_every=0),
    results_dir="results",
    seeds=(11,),
).validate()

if __name__ == "__main__":
    for s in run_seeds(cfg):
        print(f"seed={s['seed']}  rel_err={s['rel_err']:.3e}  -> {s['run_dir']}")
