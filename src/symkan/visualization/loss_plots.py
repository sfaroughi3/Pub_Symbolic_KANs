"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.visualization.loss_plots
Description: Plot of the loss components recorded in ``loss_history.csv``
by the trainer.

The plotting logic is taken from the original ``visUtil.py``; the only
change is that the "saved to" message goes through the run logger.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import os

import numpy as np

from symkan.utils.logging import log_print
from symkan.visualization.style import plt

__all__ = ["plot_loss_history"]


# ==========================================================
# Loss history plot (reads loss_history.csv written by the trainer)
# ==========================================================
def plot_loss_history(loss_csv_path: str, out_path=None,
                      skip_zero_cols: bool = True):
    """
    Plot all loss components of loss_history.csv against the global step.
    Columns that are all zero (e.g. Loss_IC for steady problems) are
    omitted; Loss_MSE and Loss_bias_REG are omitted as in the originals.
    Writes <out_path>.png and <out_path>.pdf (default: loss_history_plot).
    """
    data = np.genfromtxt(loss_csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    global_step = data["Global_Step"]

    all_fields = list(data.dtype.names)
    loss_fields = [f for f in all_fields if f.startswith("Loss_")]

    if "Loss_Total" in loss_fields:
        loss_fields.remove("Loss_Total")
        loss_fields.insert(0, "Loss_Total")

    if skip_zero_cols:
        loss_fields = [name for name in loss_fields if not np.allclose(data[name], 0.0)]

    for name in ("Loss_MSE", "Loss_bias_REG"):
        if name in loss_fields:
            loss_fields.remove(name)

    num_losses = len(loss_fields)
    colors = {}
    for i, name in enumerate(loss_fields):
        if name == "Loss_Total":
            colors[name] = "red"
        else:
            t = 0.30 + 0.50 * (i / max(1, num_losses - 1))
            colors[name] = str(t)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name in loss_fields:
        ax.plot(global_step, data[name], label=name, color=colors[name],
                linewidth=2 if name == "Loss_Total" else 1.5)

    ax.set_xlabel("Global step (Adam epochs + LBFGS steps)", fontsize=12)
    ax.set_ylabel("Loss value", fontsize=12)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
    ax.legend(frameon=True, framealpha=0.9, fontsize=10)

    if out_path is None:
        base = loss_csv_path[:-4] if loss_csv_path.lower().endswith(".csv") else loss_csv_path
        out_path = base + "_plot"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    fig.tight_layout()
    fig.savefig(out_path + ".png", dpi=240)
    fig.savefig(out_path + ".pdf", format="pdf", bbox_inches="tight", dpi=300, transparent=True)
    plt.close(fig)
    log_print(f"Saved loss plot to: {out_path}.png")
