# Project structure

The package is `symkan` (src layout, installed with `pip install -e .`).
Modules are listed in dependency order: every module only imports modules
above it, so there are no circular imports.

| Module | Responsibility | Origin |
|---|---|---|
| `symkan.utils.device` | `get_device()` / `set_device()` / `resolve_device()`; "auto" = MPS > CUDA > CPU (original priority); sets the default dtype to float32 at import | `symKanClass.py` (DEVICE) |
| `symkan.utils.logging` | `log_print()` (console + `train.log`), `set_log_path()`, `get_logger()`, `configure_console_logging()`; built on `logging` | `symKanClass.py` (log_print) |
| `symkan.primitives` | `PrimitiveLibrary`: evaluation of every primitive, plain-text and LaTeX formatting, `KNOWN_KINDS` | `primitiveUtil.py` |
| `symkan.models.network` | `SymbolicPrimitive`, `GatedLibraryKAN1D` (one edge), `SymbolicKANBlock` (one layer, Top-1 edge per unit), `SymbolicKAN` (full network + inverse parameters), `straight_through_top1` | `symKanClass.py` |
| `symkan.models.selection` | `selection_penalty`, `unit_gate_penalty`, `schedule_tau`, `maybe_snap_logits_to_argmax`, `snap_unit_gates_to_bool`, `freeze_edge_mask_from_conf`, `report_architecture_for_lbfgs`, `snapshot_soft_gates` | `symKanClass.py` |
| `symkan.problems.base` | `Problem` interface, `grad`, `mse_or_zero` | `genData.py` |
| `symkan.problems.laplace` | `LaplaceProblem`, `LAPLACE_CASES` | `genData.py` |
| `symkan.problems.van_der_pol` | `VanDerPolProblem` | `genData.py` |
| `symkan.problems.reaction_diffusion` | `ReactionDiffusionProblem` | `genData.py` |
| `symkan.problems.registry` | `PROBLEM_REGISTRY`, `register_problem`, `get_problem`, `available_problems` | `genData.py` (get_problem) |
| `symkan.visualization.style` | Agg backend + rcParams, exports `plt` | `visUtil.py` (import-time setup) |
| `symkan.visualization.loss_plots` | `plot_loss_history` | `visUtil.py` |
| `symkan.visualization.solution_plots` | `plot_solution` dispatcher, `plot_pde_solution_1d/2d`, `plot_vdp_solution` | `visUtil.py` |
| `symkan.visualization.architecture_plots` | `collect_unit_edge_alpha_structure`, `plot_alpha_grid_all_units_with_edge_conf`, `plot_gate_bars` | `visUtil.py` |
| `symkan.visualization.network_graph` | `KANVisualizer` | `visUtil.py` |
| `symkan.symbolic.audit` | `report_selected_primitives`, `eval_symbolic_selected`, `post_training_analysis` | `visUtil.py` |
| `symkan.symbolic.export` | `export_symbolic_equation_KART`, `save_symbolic_equation`, `freeze_gates_argmax` | `visUtil.py` |
| `symkan.config` | `DataConfig`, `ModelConfig`, `LossWeights`, `TrainingConfig`, `AdvancedConfig`, `ExperimentConfig`, `EXAMPLE_PRESETS`, `get_config` | `config.py` |
| `symkan.training.metrics` | `relative_error` | `symKanTraining.py` |
| `symkan.training.trainer` | `train_symkan` (Adam -> harden/snap -> LBFGS) | `symKanTraining.py` |
| `symkan.experiment` | `make_run_dir`, `run_experiment`, `append_summary`, `run_seeds` | `run.py` |
| `symkan.cli` | `symkan-run` argument parsing | `run.py` (`__main__`) |

Other directories:

- `examples/` – runnable scripts importing the package (one per paper
  example, plus a custom-problem template).
- `tests/` – pytest suite (fast, CPU, no data).
- `scripts/run_example.py` – thin wrapper around `symkan.cli.main`.
- `docs/` – this file, `methodology.md`, `customization.md`.
- `.github/workflows/ci.yml` – lint + tests.

## Data flow of one run (`run_experiment`)

```
ExperimentConfig ──> get_problem(example, problem) ──> Problem
       │                                                 │
       │            train_symkan(problem, cfg, run_dir, seed)
       │                │  problem.make_dataset()          -> data dict
       │                │  SymbolicKAN(...)                -> model
       │                │  Adam loop: problem.pde_losses() + selection_penalty + ...
       │                │  _harden_and_snap_once(): snapshot_soft_gates, plot_alpha_grid,
       │                │       freeze_edge_mask_from_conf, maybe_snap_logits_to_argmax, ...
       │                │  LBFGS loop (frozen architecture)
       │                └─> model, rel_err, data
       │
       ├─ model_final.pt, inverse_params.json
       ├─ plot_loss_history, plot_solution, plot_gate_bars
       ├─ post_training_analysis (audit; symbolic evaluator vs network)
       ├─ save_symbolic_equation (equation.txt/.tex; snaps gates in place)
       ├─ KANVisualizer.draw (architecture.png)
       └─ summary.json  (+ one row in all_runs.csv via run_seeds)
```
