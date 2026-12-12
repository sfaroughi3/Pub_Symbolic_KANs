# Symbolic-KAN for PDE / ODE problems

**Paper:** *Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
Structure for Interpretable Learning*
**Authors:** Prof. Salah A. Faroughi (original author); Dr. Farinaz Mostajeran
(code modifications and improvements)
Department of Chemical Engineering, University of Utah, Salt Lake City, UT 84112, USA.
MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi.

`symkan` is the Python package accompanying the paper: a Kolmogorov-Arnold
network whose edges select, through Gumbel-softmax gates, exactly one
primitive function from a small library, used as a physics-informed solver
for forward and inverse PDE/ODE problems.  After training, the network is
exported as a closed-form symbolic expression.

## Overview of the methodology

1. **Model** (`symkan.models`): each unit of a block owns `edges_per_unit`
   candidate edges; an edge is a gated mixture `Σ α_k · amp_k φ_k(γ_k s + β_k) + b_k`
   over the primitive library, with `α = gumbel_softmax(gates, τ)`.  A
   straight-through Top-1 mask keeps one edge per unit.  Blocks are stacked
   (with residual connections) and followed by a linear readout.  Unknown
   PDE parameters of inverse problems are trainable scalars of the model.
2. **Physics-informed loss** (`symkan.problems`): `w_data·MSE + w_pde·residual
   + w_bc·boundary + w_ic·initial`, with residuals computed by autograd.
3. **Training** (`symkan.training`): Adam/AdamW with a cosine temperature
   schedule and a ramped selection penalty (entropy + off-winner mass), then
   *hardening* (edge mask frozen, gate logits snapped to one-hot, unit gates
   snapped) and LBFGS fine-tuning of the continuous parameters only.
4. **Symbolic export and audit** (`symkan.symbolic`): the selected primitives
   are composed into LaTeX / plain-text expressions, and a faithful symbolic
   evaluator is compared with the network.

Three ready-to-run examples are included:

| Example | Problem | Type |
|---|---|---|
| `laplace` | Laplace / Poisson, `-Δu = f` on `[0,1]^2` | forward |
| `van_der_pol` | `x' = a y`, `y' = μ(1-x^b) y - c x` | inverse (a, μ, c) |
| `reaction_diffusion` | `D u_xx + κ tanh(u) = f(x)` on `[-2,2]` | inverse (κ) |

## Features

- Installable package (`src/` layout), importable from any directory.
- One validated configuration object (`ExperimentConfig`) with the paper's
  settings as defaults; override any value without touching the core.
- Extensible problem registry: add a PDE/ODE by subclassing `Problem`.
- Every run writes to its own timestamped folder (never overwrites) with a
  full `config.json`, log, loss history, checkpoints, plots, symbolic
  equation and summary.
- Command-line entry point `symkan-run`, example scripts, tests, CI.

## Project structure

```
symbolic-kan/
├── README.md, LICENSE, CITATION.cff, pyproject.toml
├── .gitignore, .gitattributes, .editorconfig, .pre-commit-config.yaml
├── src/symkan/
│   ├── __init__.py          public API
│   ├── config.py            ExperimentConfig + presets of the three examples
│   ├── experiment.py        run directory, training, post-processing, summary
│   ├── cli.py               `symkan-run` command line
│   ├── primitives.py        PrimitiveLibrary (evaluation + text/LaTeX formatting)
│   ├── models/              network.py (SymbolicKAN), selection.py (penalties, schedules, hardening)
│   ├── problems/            base.py, laplace.py, van_der_pol.py, reaction_diffusion.py, registry.py
│   ├── training/            trainer.py (Adam -> snap -> LBFGS), metrics.py
│   ├── symbolic/            audit.py (faithful evaluator, audit), export.py (equation export)
│   ├── visualization/       loss, solution, architecture plots; network graph
│   └── utils/               device selection, run logger
├── examples/                four documented scripts (+ README)
├── tests/                   pytest suite (+ README)
├── docs/                    project_structure.md, methodology.md, customization.md
├── scripts/run_example.py   standalone counterpart of the original run.py
└── .github/workflows/ci.yml lint + tests
```

`docs/project_structure.md` describes every module; `docs/methodology.md`
maps the code to the method; `docs/customization.md` lists what to change.

## Installation

Python >= 3.9.  From the project root:

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -e .            # package + runtime dependencies (torch, numpy, scipy, matplotlib, networkx)
pip install -e ".[dev]"     # additionally pytest and ruff
```

On a machine without a GPU you may prefer the smaller CPU-only torch wheel:
`pip install torch --index-url https://download.pytorch.org/whl/cpu` before
`pip install -e .`.  A GPU (CUDA or Apple MPS) is used automatically when
available; no LaTeX installation is needed for the plots.

## Quick start

```python
from symkan import get_config, run_seeds

cfg = get_config("laplace", results_dir="results", seeds=[11])
run_seeds(cfg)             # -> results/laplace/run_<timestamp>_seed11/
```

or from the command line:

```bash
symkan-run                                   # laplace preset, seed 11
symkan-run --example reaction_diffusion
symkan-run --example van_der_pol --seed 22 --seed 33 --device cpu
symkan-run --config results/laplace/run_.../config.json   # re-run a saved configuration
```

## Configuring paths, parameters and devices

All settings live in one `ExperimentConfig` (see `src/symkan/config.py`):

| Section | Content | Example override |
|---|---|---|
| `results_dir` | where `results/<example>/run_*/` is created | `results_dir="/data/symkan"` |
| `seeds` | one run per seed | `seeds=[11, 22, 33]` |
| `problem` | the mathematics (domain, true parameters, initial guesses, Laplace `case`) | `problem={"case": "laplace_sin_sinh"}` |
| `data` | `n_colloc`, `n_bc`, `n_ic`, `n_measu`, `n_val` | `data={"n_measu": 50}` |
| `model` | `hidden_units`, `edges_per_unit`, `num_blocks`, `lib` | `model={"lib": ("sin", "cos", "exp")}` |
| `loss_weights` | `w_pde`, `w_bc`, `w_data`, `w_ic` | `loss_weights={"w_pde": 0.5}` |
| `training` | epochs, Adam/LBFGS split, `lr`, logging, checkpoints, `device` | `training={"epochs": 3000, "device": "cpu"}` |
| `advanced` | selection / hardening internals of the method | leave unchanged |

```python
cfg = get_config("reaction_diffusion",
                 results_dir="results", seeds=[11, 22],
                 data={"n_measu": 50},
                 training={"epochs": 3000, "adam_epochs": 2800, "lbfgs_steps": 200})
cfg.save_json("my_experiment.json")       # reusable with  symkan-run --config my_experiment.json
```

The device can also be forced with the environment variable
`SYMKAN_DEVICE=cpu`.  Invalid values raise a `ConfigError` with a clear
message (`get_config` validates; call `cfg.validate()` after manual edits).

### Laplace / Poisson reference solutions

`problem["case"]` selects the pair `(u, f)` with `f = -Δu`:

| case | u(x,y) | f |
|---|---|---|
| `poisson_sin_sin` | sin(πx) sin(πy) | 2π² sin(πx) sin(πy) |
| `laplace_sin_sinh` | sin(πx) sinh(πy) | 0 (the original example) |

To add a case, add one `(u, f)` entry to `LAPLACE_CASES` in
`src/symkan/problems/laplace.py`.

## Running the examples

```bash
python examples/example_01_laplace_poisson.py
python examples/example_02_van_der_pol.py
python examples/example_03_reaction_diffusion.py
python examples/example_04_custom_problem.py      # template for your own problem
```

Each script explains its inputs, outputs and safe-to-modify parameters in
its docstring; see `examples/README.md`.

## Results directory

Every run writes to its own folder, so nothing is overwritten:

```
results/<example>/
├── all_runs.csv                         one row per run (seed, rel_err, learned parameters)
└── run_<YYYYmmdd_HHMMSS>_seed<seed>/
    ├── config.json                      full configuration of this run (+ seed, device)
    ├── train.log                        log (losses, selected primitives, audit, equation)
    ├── loss_history.csv / loss_history_plot.png|pdf
    ├── model_best.pt, model_final.pt, model_adam_epoch<N>.pt
    ├── solution_*.png|pdf (+ .npy)      learned vs reference solution
    │     laplace:            solution_pde_solution.*, solution_*_solution.npy
    │     reaction_diffusion: solution_pde1d_u_and_error.*
    │     van_der_pol:        solution_vdp_full.*, solution_vdp_errors.*, solution_*.npy
    ├── inverse_params.json              learned / true / initial values (inverse problems)
    ├── equation.txt, equation.tex       symbolic expression(s) of the trained network
    ├── architecture.png                 network graph with the selected primitive of each unit
    ├── summary.json                     example, seed, relative error, learned parameters
    └── viz/                             alpha_grid_edges.*, gates_b<block>_u<unit>.png
```

## Adding a new problem or experiment

1. Subclass `symkan.problems.Problem` and implement `u_true`, `make_dataset`
   and `pde_losses` (keep the 8-tuple return of `pde_losses`); set
   `in_dim`, `out_dim`, `input_names`, `output_names`, `plot_kind`
   (`"1d"`, `"2d"` or `"vdp"`) and, for inverse problems, `param_names` and
   `inverse_init`.
2. `register_problem("my_name", MyProblem)`.
3. Build an `ExperimentConfig(example="my_name", problem={...}, data=..., model=...)`
   and call `run_seeds(cfg)`.

`examples/example_04_custom_problem.py` is a complete template.  For a new
experiment on a built-in problem, only `get_config(..., **overrides)` is
needed; see `docs/customization.md`.

## Tests and static checks

```bash
pip install -e ".[dev]"
ruff check src tests examples scripts    # lint
pytest                                   # ~90 fast CPU tests, no data needed
```

The CI workflow (`.github/workflows/ci.yml`) runs the same two commands on
Python 3.9 and 3.12.  The tests check imports, configuration defaults and
validation, the primitive library, the model's discrete-selection
machinery, the consistency of the reference solutions/source terms, and a
6-epoch end-to-end run; they do **not** reproduce the paper's results.

## Git workflow

The project is ready to be initialised as a repository:

```bash
git init && git add . && git commit -m "Symbolic-KAN research code, packaged"
pip install pre-commit && pre-commit install        # optional lint hooks
```

`results/`, checkpoints and caches are ignored (`.gitignore`); source and
example files are tracked.

## Known limitations and requirements

- Full-length runs (10 800 epochs) are computationally heavy; use a GPU or
  reduce `training.epochs` / `adam_epochs` / `lbfgs_steps` for exploration.
- The Van der Pol reference solution uses `scipy.integrate.solve_ivp`; the
  Van der Pol plots assume exactly two outputs and parameter names
  `(a, mu, c)`.
- The symbolic export (`save_symbolic_equation`) snaps the model's gate
  logits in place, as in the original code; `model_final.pt` is saved before
  that step.
- `matplotlib` is switched to the non-interactive `Agg` backend when
  `symkan.visualization` is imported.

## Citation

See `CITATION.cff`.  Please cite the paper *Symbolic-KAN: Kolmogorov-Arnold
Networks with Discrete Symbolic Structure for Interpretable Learning*
(Salah A. Faroughi; code modifications by Farinaz Mostajeran, University of
Utah).  Publication details, DOI and repository URL should be added to
`CITATION.cff` once available.
