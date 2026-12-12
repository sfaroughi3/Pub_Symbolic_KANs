"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.visualization.architecture_plots
Description: Plots of the discrete architecture: the per-unit grid of
primitive probabilities (alpha) and edge confidences, and the per-unit gate
bar charts written to ``<run_dir>/viz/``.

The plotting logic is taken from the original ``visUtil.py``; the only
change is that "saved to" messages go through the run logger.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import os

import numpy as np
import torch

from symkan.utils.logging import log_print
from symkan.visualization.style import plt

__all__ = ["collect_unit_edge_alpha_structure", "plot_alpha_grid_all_units_with_edge_conf", "plot_gate_bars"]


# ==========================================================
# Architecture plots: alpha grid per unit/edge and gate bars
# ==========================================================
def collect_unit_edge_alpha_structure(model, unit_alive_threshold: float = 0.5):
    """
    Returns a list of entries, one per unit across all blocks:

      (block_idx, unit_idx, edge_alphas, edge_conf_vec, alive_flag)

    where:
      - edge_alphas[e] is a (num_prims,) numpy array of softmax logits for that edge
      - edge_conf_vec[e] = max(edge_alphas[e])
      - alive_flag is computed from block.unit_logit with given threshold

    IMPORTANT:
      - If phi_e.gates_soft exists, use it (pre-snap logits).
      - Otherwise, fall back to phi_e.gates.
    """
    lib = list(model.lib_names)
    num_prims = len(lib)

    unit_entries = []

    for bi, block in enumerate(model.blocks):
        # unit alive flags
        unit_alive_flags = None
        if hasattr(block, "unit_logit") and block.unit_logit is not None:
            logits_u = block.unit_logit.detach().cpu().view(-1)
            probs_u = torch.sigmoid(logits_u)
            unit_alive_flags = probs_u > unit_alive_threshold

        edge_idx = 0
        for uj in range(block.hidden_units):
            edge_alphas = []
            edge_confs = []

            for e in range(block.edges_per_unit):
                phi_e = block.phi[edge_idx]

                # Use pre-snap soft logits if available
                if hasattr(phi_e, "gates_soft") and phi_e.gates_soft is not None:
                    gates = phi_e.gates_soft.detach().cpu()
                else:
                    gates = phi_e.gates.detach().cpu()

                alpha_vec = torch.softmax(gates, dim=0).numpy()  # (num_prims,)
                edge_alphas.append(alpha_vec)

                conf = float(alpha_vec.max())
                edge_confs.append(conf)

                edge_idx += 1

            edge_conf_vec = np.array(edge_confs, dtype=float)

            # alive flag
            if unit_alive_flags is not None and uj < len(unit_alive_flags):
                alive = bool(unit_alive_flags[uj].item())
            else:
                alive = True

            unit_entries.append((bi, uj, edge_alphas, edge_conf_vec, alive))

    return unit_entries, lib


def plot_alpha_grid_all_units_with_edge_conf(
    model,
    run_dir,
    top_units: int = 24,
    ylim_prim=(0.0, 1.05),
    ylim_edge=(0.0, 1.05),
    unit_alive_threshold: float = 0.5,
):
    os.makedirs(os.path.join(run_dir, "viz"), exist_ok=True)

    # ---- use shared collector ----
    unit_entries, lib = collect_unit_edge_alpha_structure(
        model, unit_alive_threshold=unit_alive_threshold
    )
    num_prims = len(lib)

    # Limit rows
    unit_entries = unit_entries[:top_units]
    if not unit_entries:
        log_print("No units found to plot.")
        return

    num_rows = len(unit_entries)
    num_edges = len(unit_entries[0][2])      # edges per unit
    total_cols = num_edges + 1               # +1 for edge-confidence panel

    fig_width = 2.3 * total_cols
    fig_height = 1.6 * num_rows
    fig, axes = plt.subplots(
        nrows=num_rows,
        ncols=total_cols,
        figsize=(fig_width, fig_height),
        sharex=False,
        sharey=False,
    )

    # normalize axes
    if num_rows == 1 and total_cols == 1:
        axes = np.array([[axes]])
    elif num_rows == 1:
        axes = axes[None, :]
    elif total_cols == 1:
        axes = axes[:, None]

    x_prim = np.arange(num_prims)
    x_edge = np.arange(num_edges)

    for row_idx, (bi, uj, edge_alphas, edge_conf_vec, alive) in enumerate(unit_entries):
        # primitives per edge
        for e in range(num_edges):
            ax = axes[row_idx, e]
            alpha_vec = edge_alphas[e]
            sel_prim = int(np.argmax(alpha_vec))

            ax.bar(
                x_prim,
                alpha_vec,
                width=0.7,
                alpha=0.7,
                edgecolor="k",
                linewidth=0.3,
            )
            ax.axvline(sel_prim, color="red", linewidth=2.0, alpha=0.9)
            ax.set_ylim(*ylim_prim)

            if row_idx == num_rows - 1:
                ax.set_xticks(x_prim)
                ax.set_xticklabels(lib, rotation=45, ha="right", fontsize=12)
            else:
                ax.set_xticks([])

            if e == 0:
                ax.set_ylabel(r"$\ell_{%d}-k_{%d}$" % (bi, uj), fontsize=12)
            else:
                ax.set_yticks([])
                ax.set_yticklabels([])

            if row_idx == 0:
                ax.set_title(fr"$e_{{{e}}}$", fontsize=12)

        # edge-confidence panel
        ax_edge = axes[row_idx, total_cols - 1]
        sel_edge = int(np.argmax(edge_conf_vec))

        ax_edge.bar(
            x_edge,
            edge_conf_vec,
            width=0.7,
            alpha=0.7,
            color="skyblue",
            edgecolor="k",
            linewidth=0.3,
        )
        ax_edge.axvline(sel_edge, color="green", linewidth=2.0, alpha=0.9)
        ax_edge.set_ylim(*ylim_edge)

        if row_idx == num_rows - 1:
            ax_edge.set_xticks(x_edge)
            ax_edge.set_xticklabels(
                [fr"$e_{{{e}}}$" for e in range(num_edges)],
                rotation=0,
                ha="center",
                fontsize=12,
            )
        else:
            ax_edge.set_xticks([])

        ax_edge.set_yticks([])
        ax_edge.set_ylabel(r"$\ell_{%d}-k_{%d}$" % (bi, uj), fontsize=9)

        if row_idx == 0:
            ax_edge.set_title("Edge/Node Selection", fontsize=11)

    fig.text(
        0.01,
        0.5,
        r"Primitive probability $\alpha$",
        va="center",
        rotation="vertical",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.04, 0.05, 1.0, 0.95])

    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    png_path = os.path.join(viz_dir, "alpha_grid_edges.png")
    fig.savefig(png_path, dpi=300)

    pdf_path = os.path.join(viz_dir, "alpha_grid_edges.pdf")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight",
                dpi=300, transparent=True)

    plt.close(fig)

    log_print(f"Saved PNG: {png_path}")
    log_print(f"Saved PDF: {pdf_path}")


def plot_gate_bars(model, run_dir, top_units=24):
    os.makedirs(os.path.join(run_dir, "viz"), exist_ok=True)
    lib = model.lib_names
    unit_counter = 0
    for bi, block in enumerate(model.blocks):
        edge = 0
        for j in range(block.hidden_units):
            if unit_counter >= top_units:
                return
            fig, axes = plt.subplots(1, block.edges_per_unit, figsize=(3.4*block.edges_per_unit, 3.0), constrained_layout=True)
            if block.edges_per_unit == 1: axes = [axes]
            for e in range(block.edges_per_unit):
                a = torch.softmax(block.phi[edge].gates.detach().cpu(), dim=0).numpy()
                axes[e].bar(np.arange(len(lib)), a)
                axes[e].set_xticks(np.arange(len(lib)))
                axes[e].set_xticklabels(lib, rotation=60, ha='right', fontsize=8)
                axes[e].set_title(f"B{bi} U{j} E{e}")
                edge += 1
            fig.savefig(os.path.join(run_dir, "viz", f"gates_b{bi}_u{j}.png"), dpi=220)
            plt.close(fig)
            unit_counter += 1
