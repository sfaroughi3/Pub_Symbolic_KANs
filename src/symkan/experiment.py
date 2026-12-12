"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.experiment
Description: The end-to-end workflow of one example.  For every seed it
creates the run directory, trains the model, and writes the plots, the
symbolic equation, the learned parameters and a summary.

This module corresponds to the original ``run.py`` (which replaced
mainAllNoise_laplace.py, mainAll_van_der_pole.py and
mainAll_reaction_diffusion.py).  The sequence of post-processing steps is
unchanged.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import torch

from symkan.config import ExperimentConfig
from symkan.problems.registry import get_problem
from symkan.symbolic.audit import post_training_analysis
from symkan.symbolic.export import save_symbolic_equation
from symkan.training.trainer import train_symkan
from symkan.utils.device import get_device, set_device
from symkan.utils.logging import log_print, set_log_path
from symkan.visualization.architecture_plots import plot_gate_bars
from symkan.visualization.loss_plots import plot_loss_history
from symkan.visualization.network_graph import KANVisualizer
from symkan.visualization.solution_plots import plot_solution

__all__ = ["make_run_dir", "run_experiment", "append_summary", "run_seeds"]


def make_run_dir(results_dir: Union[str, Path], example: str, seed: int) -> Path:
    """<results_dir>/<example>/run_<YYYYmmdd_HHMMSS>_seed<seed>/  (never overwrites)."""
    base = Path(results_dir) / example
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / f"run_{ts}_seed{seed}"
    k = 1
    while run_dir.exists():               # same second & seed: add a suffix
        run_dir = base / f"run_{ts}_seed{seed}_{k}"
        k += 1
    run_dir.mkdir(parents=True)
    return run_dir


def run_experiment(cfg: ExperimentConfig, seed: int) -> Dict[str, Any]:
    """
    Train and post-process one run of ``cfg`` with the given seed.

    Returns the summary dictionary (example, seed, run_dir, rel_err and the
    learned parameters of inverse problems), which is also written to
    ``<run_dir>/summary.json``.
    """
    cfg = cfg.validate()
    set_device(cfg.training.device)
    device = get_device()

    example = cfg.example
    run_dir = make_run_dir(cfg.results_dir, example, seed)
    set_log_path(run_dir / "train.log")

    problem = get_problem(example, cfg.problem)

    log_print("=" * 70)
    log_print(f"[START] example={example}, seed={seed}, device={device}")
    log_print(f"[PROBLEM] {problem.describe()}")
    log_print(f"[RUN_DIR] {run_dir}")
    log_print("=" * 70)

    # Save the complete configuration of this run
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**cfg.to_dict(), "seed": seed, "device": str(device)}, f, indent=2, default=str)

    # ---- training ----
    model, rel_err, data = train_symkan(problem, cfg, run_dir, seed)
    torch.save(model.state_dict(), run_dir / "model_final.pt")

    # ---- learned parameters of inverse problems ----
    learned: Dict[str, float] = {}
    if problem.num_inverse_params > 0:
        learned = {n: float(p.detach().cpu().item())
                   for n, p in zip(problem.param_names, model.inverse_params)}
        with open(run_dir / "inverse_params.json", "w", encoding="utf-8") as f:
            json.dump({"learned": learned, "true": problem.true_params,
                       "init": list(problem.inverse_init)}, f, indent=2)
        log_print(f"[INVERSE] learned={learned}  true={problem.true_params}")

    # ---- plots, audit and symbolic export (same order as the original run.py) ----
    plot_loss_history(str(run_dir / "loss_history.csv"))
    plot_solution(problem, model, data, path_prefix=str(run_dir / "solution"))
    plot_gate_bars(model, str(run_dir), top_units=24)
    post_training_analysis(model, data["x_val"], data["y_val"], str(run_dir),
                           input_names=problem.input_names)
    # NOTE: save_symbolic_equation snaps the gate logits of `model` in place
    # (original behaviour); model_final.pt above was saved before this step.
    save_symbolic_equation(model, str(run_dir), input_names=problem.input_names,
                           output_names=problem.output_names)
    KANVisualizer().draw(model, out_path=str(run_dir / "architecture.png"),
                         input_names=problem.input_names)

    # ---- summary ----
    summary: Dict[str, Any] = {"example": example, "seed": seed, "run_dir": str(run_dir),
                               "rel_err": float(rel_err), **{f"learned_{k}": v for k, v in learned.items()}}
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log_print(f"[FINISHED] example={example}, seed={seed}, rel_err={rel_err:.3e}")
    return summary


def append_summary(results_dir: Union[str, Path], example: str, summary: Dict[str, Any]) -> Path:
    """Append one row per run to <results_dir>/<example>/all_runs.csv."""
    path = Path(results_dir) / example / "all_runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        if new_file:
            w.writeheader()
        w.writerow(summary)
    return path


def run_seeds(cfg: ExperimentConfig, seeds: Optional[Iterable[int]] = None) -> List[Dict[str, Any]]:
    """
    Run ``run_experiment`` for every seed (default: ``cfg.seeds``) and append
    each summary to ``all_runs.csv``.

    As in the original entry point, one failed seed does not stop a
    multi-seed study (the error is logged and the next seed starts); for a
    single seed the exception is re-raised so the full traceback is shown.
    Returns the list of summaries of the successful runs.
    """
    cfg = cfg.validate()
    seeds = list(seeds) if seeds is not None else list(cfg.seeds)
    summaries: List[Dict[str, Any]] = []
    for seed in seeds:
        try:
            summary = run_experiment(cfg, seed)
            append_summary(cfg.results_dir, cfg.example, summary)
            summaries.append(summary)
        except Exception as e:  # noqa: BLE001 - deliberate: isolate failing seeds in a multi-seed study
            log_print(f"[ERROR] example={cfg.example}, seed={seed} failed: {e}")
            if len(seeds) == 1:
                raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return summaries


# Keep the original helper name available for scripts written against run.py.
run_one = run_experiment
