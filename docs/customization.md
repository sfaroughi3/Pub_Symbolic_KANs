# Customization guide

Everything a user is expected to change is reachable through
`ExperimentConfig` (`src/symkan/config.py`); the scientific core
(`models/`, `problems/`, `training/`, `symbolic/`) does not need editing.

## 1. Run a preset with different settings

```python
from symkan import get_config, run_seeds

cfg = get_config(
    "reaction_diffusion",
    results_dir="/data/symkan",                 # output location
    seeds=[11, 22, 33],                         # one run per seed
    problem={"inverse_init": [0.3]},            # merged into the preset's problem dict
    data={"n_measu": 50, "n_colloc": 5000},
    model={"lib": ("sin", "cos", "exp", "tanh")},
    loss_weights={"w_pde": 0.5},
    training={"epochs": 3000, "adam_epochs": 2800, "lbfgs_steps": 200, "device": "cpu"},
)
run_seeds(cfg)
```

Sections given as dicts are *merged* into the preset (unspecified keys keep
the paper's values).  Unknown keys and invalid values raise `ConfigError`.

Command line equivalents: `symkan-run --example reaction_diffusion --seed 11
--seed 22 --device cpu --epochs 3000 --adam-epochs 2800 --lbfgs-steps 200`;
for anything else save a JSON (`cfg.save_json(path)`) and use
`symkan-run --config path`.

## 2. What each section means

| Section / key | Meaning | Notes |
|---|---|---|
| `problem` (dict) | constructor arguments of the Problem class | Laplace: `in_dim`, `case`, `bc_noise_std`; Van der Pol: `true_params`, `inverse_init`, `x0`, `y0`, `t_final`, `dt`; reaction-diffusion: `true_params`, `inverse_init`, `domain_half_size`, `omega` |
| `data.n_colloc` | interior collocation points (PDE residual) | |
| `data.n_bc` | boundary points | split over the sides (`n_bc // 4` per side for Laplace, `n_bc // 2` for reaction-diffusion); unused for Van der Pol |
| `data.n_ic` | initial-condition points | only Van der Pol uses an IC (always one point, `n_ic` is informational) |
| `data.n_measu` | interior measurement points | enter the data term of the inverse problems; not used in the Laplace loss |
| `data.n_val` | validation points | |
| `model.lib` | primitive names available on every edge | names in `PrimitiveLibrary.KNOWN_KINDS` |
| `model.hidden_units`, `edges_per_unit`, `num_blocks` | network size | |
| `loss_weights.*` | weights of data / PDE / BC / IC terms | |
| `training.epochs` | total planned epochs (used by the cosine schedules) | |
| `training.adam_epochs` | Adam epochs before switching to LBFGS | |
| `training.lbfgs_steps`, `lbfgs_max_iter` | LBFGS outer steps / inner iterations | early stopping may end sooner |
| `training.lr` | Adam learning rate (gate parameters use `0.2 lr`) | |
| `training.use_lbfgs` | `False` = Adam only | |
| `training.print_every`, `ckpt_every` | logging / checkpoint frequency (0 = no checkpoints) | |
| `training.device` | `"auto"`, `"cpu"`, `"cuda"`, `"cuda:1"`, `"mps"` | `SYMKAN_DEVICE` env var also works |
| `advanced.*` | internal settings of the selection procedure | leave unchanged unless you know the method well |

## 3. Add a Laplace/Poisson reference solution

Add one entry to `LAPLACE_CASES` in `src/symkan/problems/laplace.py`:

```python
"my_case": (
    lambda x1, x2: <u(x1, x2) as torch expression>,
    lambda x1, x2: <f = -Laplacian(u)>,
),
```

then `get_config("laplace", problem={"case": "my_case"})`.  The test
`tests/test_problems.py::test_laplace_cases_are_consistent` checks every
case with autograd.

## 4. Add a new problem (equation)

Subclass `Problem` (see `examples/example_04_custom_problem.py`):

```python
from symkan import Problem, register_problem
from symkan.problems import grad, mse_or_zero

class MyProblem(Problem):
    name = "my_problem"; in_dim = 1; out_dim = 1
    input_names = ("x",); output_names = ("u",)
    plot_kind = "1d"                 # "1d" | "2d" | "vdp"
    param_names = ("kappa",)         # () for a forward problem
    inverse_init = [0.1]

    def u_true(self, x_raw): ...
    def make_dataset(self, n_colloc, n_bc, n_ic, n_val, n_measu, device=None): ...
    def pde_losses(self, model, data, device): ...   # return the 8-tuple

register_problem("my_problem", MyProblem)
```

`make_dataset` must return a dict with at least `x_colloc`, `x_bc`, `y_bc`,
`x_ic`, `y_ic`, `x_val`, `y_val`, `x_measu`, `y_measu` (empty tensors are
fine) plus whatever `pde_losses` needs (e.g. `f_colloc`).  Then build an
`ExperimentConfig(example="my_problem", ...)` and call `run_seeds`.

## 5. Add a new plot kind

`plot_solution` in `src/symkan/visualization/solution_plots.py` dispatches on
`problem.plot_kind`; add a branch and a plotting function there if none of
`"1d"`, `"2d"`, `"vdp"` fits.

## 6. Use the trained model yourself

```python
from symkan import get_config
from symkan.experiment import run_experiment
summary = run_experiment(get_config("laplace"), seed=11)
# or load a checkpoint:
import torch
from symkan import SymbolicKAN
model = SymbolicKAN(in_dim=2, hidden_units=6, edges_per_unit=3, num_blocks=4,
                    lib=("sin","cos","exp","x","x2","const","sinh","cosh"), use_unit_gates=False)
model.load_state_dict(torch.load(f"{summary['run_dir']}/model_final.pt", map_location="cpu"))
```

(The constructor arguments must match the run's `config.json`; `edge_mask`
buffers are part of the state dict.)
