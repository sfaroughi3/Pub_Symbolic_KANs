"""End-to-end smoke test on a tiny configuration (seconds on a CPU).

This checks that the pipeline runs and writes its files; it makes NO claim
about the scientific quality of such a short run.
"""

import json

import pytest

from symkan.experiment import run_seeds
from symkan.training.metrics import relative_error


def test_relative_error():
    import torch

    y = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert relative_error(y, y) == 0.0
    assert relative_error(torch.zeros_like(y), y) == pytest.approx(1.0)


def test_run_seeds_writes_expected_files(tmp_path, tiny_config):
    from symkan.utils.logging import configure_console_logging

    configure_console_logging(False)
    try:
        cfg = tiny_config.with_overrides(results_dir=str(tmp_path), seeds=[3])
        summaries = run_seeds(cfg)
    finally:
        configure_console_logging(True)

    assert len(summaries) == 1
    s = summaries[0]
    assert s["example"] == "reaction_diffusion" and s["seed"] == 3
    assert "learned_kappa" in s

    run_dir = tmp_path / "reaction_diffusion"
    runs = list(run_dir.glob("run_*_seed3"))
    assert len(runs) == 1
    run = runs[0]
    for name in ("config.json", "train.log", "loss_history.csv", "loss_history_plot.png",
                 "model_best.pt", "model_final.pt", "inverse_params.json", "equation.txt",
                 "equation.tex", "architecture.png", "summary.json",
                 "solution_pde1d_u_and_error.png", "viz/alpha_grid_edges.png"):
        assert (run / name).exists(), name
    assert (run_dir / "all_runs.csv").exists()

    saved = json.loads((run / "config.json").read_text())
    assert saved["seed"] == 3 and saved["device"] == "cpu"
    assert saved["training"]["epochs"] == 6
