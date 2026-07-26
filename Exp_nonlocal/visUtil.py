"""Symbolic--KAN: Kolmogorov-Arnold Networks with Discrete Symbolic Structure  
   for Interpretable Learning

DEVELOPED AT:  
    Department of Chemical Engineering  
    University of Utah, Salt Lake City  
    Utah 84112, USA  

ORIGINAL AUTHOR:  
    Prof. Salah A. Faroughi  

CODE MODIFICATIONS AND IMPROVEMENTS:  
    Dr. Farinaz Mostajeran  


MIT License

Copyright (c) 2024 Prof. Salah A. Faroughi  


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import os, math, time, json, csv
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"

from genDataUtil import *
from primitiveUtil import *

# -------------------- Device & run dir --------------------
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
torch.set_default_dtype(torch.float32)

LOG_PATH = None

def set_log_path(path):
    global LOG_PATH
    LOG_PATH = path

def log_print(*args):
    global LOG_PATH
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    if LOG_PATH is not None:
        with open(LOG_PATH, "a") as f:
            f.write(msg + "\n")
            
            
# ==========================================================
# Plot loss items (REGRESSION + PDE compatible)
# ==========================================================
def plot_loss_history(loss_csv_path: str, out_path: str | None = None,
                      skip_zero_cols: bool = True):
    """
    Read loss_history.csv and plot all loss components vs global_step.

    Supports BOTH regression and PDE modes.
    New columns handled:
        - loss_mse
        - loss_pde
        - loss_bc
        - loss_ic
        - loss_sel
        - loss_bias_reg
        - loss_gate_reg

    Args:
        loss_csv_path : str : path to loss_history.csv
        out_path      : optional output PNG path
        skip_zero_cols: if True, omits columns whose values are ALL zero
                        (useful because in regression PDE columns are 0).
    """

    # Load CSV with numpy (keeps column names)
    data = np.genfromtxt(loss_csv_path, delimiter=",", names=True,
                         dtype=None, encoding="utf-8")

    # Extract global step (shared x-axis)
    global_step = data["Global_Step"]

    # Identify all loss columns
    all_fields = list(data.dtype.names)
    loss_fields = [f for f in all_fields if f.startswith("Loss_")]

    # Put loss_total first (red)
    if "Loss_Total" in loss_fields:
        loss_fields.remove("Loss_Total")
        loss_fields.insert(0, "Loss_Total")

    # Optionally skip columns that are all zero (PDE columns in regression mode or MSE in PDE)
    if skip_zero_cols:
        pruned_loss_fields = []
        for name in loss_fields:
            col = data[name]
            if np.allclose(col, 0.0):
                continue
            pruned_loss_fields.append(name)
        loss_fields = pruned_loss_fields

    # Prepare grayscale color scheme
    num_losses = len(loss_fields)
    colors = {}

    for i, name in enumerate(loss_fields):
        if name == "Loss_Total":
            colors[name] = "red"
        else:
            # nice gray scale (0.3 to 0.8)
            t = 0.30 + 0.50 * (i / max(1, num_losses - 1))
            colors[name] = str(t)

    # Plotting
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # remove any fiedl you want
    
    if "Loss_bias_REG" in loss_fields:
        loss_fields.remove("Loss_bias_REG")
    
    for name in loss_fields:
        y = data[name]
        ax.plot(global_step,
                y,
                label=name,
                color=colors[name],
                linewidth=2 if name == "Loss_Total" else 1.5)

    ax.set_xlabel("Global step (Adam epochs + LBFGS steps)", fontsize=12)
    ax.set_ylabel("Loss value", fontsize=12)
    ax.set_yscale("log")
#    ax.set_title("Training Loss Components (Regression / PDE)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)

    ax.legend(frameon=True, framealpha=0.9, fontsize=10)

    if out_path is None:
        if loss_csv_path.lower().endswith(".csv"):
            out_path = loss_csv_path[:-4] + "_plot.png"
        else:
            out_path = loss_csv_path + "_loss_plot.png"

    # ensure directory exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig.tight_layout()

    # Save PNG
    fig.savefig(out_path + ".png", dpi=240)

    # Save PDF
    fig.savefig(out_path + ".pdf", format="pdf",
                bbox_inches="tight", dpi=300, transparent=True)
        
    plt.close(fig)
    print(f"Saved loss plot to: {out_path}")


# ==========================================================
# Visualization – Regression + PDE Compatible
# ==========================================================

# ==========================================================
# Top-level visualization wrapper
# ==========================================================
def plot_fit_and_residual_with_extrap(
    Xtr_net, Ytr,
    Xval_net, Yval,
    Xtr_raw, Xval_raw, x_meas_raw, y_meas,
    model, path_prefix,
    extrap_frac: float = 0.2,
    n_extrap: int = 200,
    if_pde_problem: bool = False,
):
    """
    Dimension-aware visualization.


    PDE:
      - Only heatmaps (true, pred, error)
      - No training scatter, no extrapolation
    """

    model.eval()
    device = Xval_net.device
    # set the proper function to generate the true values
    if if_pde_problem:
        true_fn = u_true_pde_nd
    else:
        true_fn = f_true
        
    # Fix input shapes
    if Xval_raw.ndim == 1:
        Xval_raw = Xval_raw.unsqueeze(1)
    if Xtr_raw is not None and Xtr_raw.ndim == 1:
        Xtr_raw = Xtr_raw.unsqueeze(1)

    in_dim = Xval_raw.shape[1]
    print(if_pde_problem,in_dim,true_fn)
    
    plot_pde_solution_1d(
        Xval_net= Xval_net,
        Xval_raw = Xval_raw,
        x_meas_raw = x_meas_raw,
        y_meas = y_meas,
        model = model,
        path_prefix = path_prefix,
        pde_true_fn = true_fn,
    )
    
    return

# ==========================================================
#  PDE-specific visualization
# ==========================================================



def plot_pde_solution_1d(
    Xval_net,
    Xval_raw,
    x_meas_raw,
    y_meas,
    model,
    path_prefix,
    pde_true_fn,
):
    device = Xval_net.device
    model.eval()

    # ----------------------------------------------------------
    # 1) Predict u and Du on validation grid
    # ----------------------------------------------------------
    #VS = 1.0

    Xval_net = Xval_net.clone().detach().requires_grad_(True)

    H_pred, _, _, _ = model(Xval_net)   # H = Du

    dHdx = torch.autograd.grad(
        H_pred,
        Xval_net,
        grad_outputs=torch.ones_like(H_pred),
        create_graph=False,
        retain_graph=False
    )[0]

    u_pred = H_pred + dHdx #/ VS
    Du_pred = H_pred

    # ----------------------------------------------------------
    # Ground truth
    # ----------------------------------------------------------
    with torch.no_grad():
        u_and_Du_true_val = pde_true_fn(Xval_raw[:, 0:1])

    # ----------------------------------------------------------
    # Move to numpy
    # ----------------------------------------------------------
    x_val = Xval_raw[:, 0].detach().cpu().numpy()

    u_pred_np  = u_pred[:, 0].detach().cpu().numpy()
    Du_pred_np = Du_pred[:, 0].detach().cpu().numpy()

    u_true_np  = u_and_Du_true_val[:, 0].detach().cpu().numpy()
    Du_true_np = u_and_Du_true_val[:, 1].detach().cpu().numpy()

    # ----------------------------------------------------------
    # Sort by x
    # ----------------------------------------------------------
    idx = np.argsort(x_val)

    x_val       = x_val[idx]
    u_pred_np   = u_pred_np[idx]
    u_true_np   = u_true_np[idx]
    Du_pred_np  = Du_pred_np[idx]
    Du_true_np  = Du_true_np[idx]

    # ----------------------------------------------------------
    # Measurement data
    # ----------------------------------------------------------
    if x_meas_raw is not None and x_meas_raw.numel() > 0:
        x_meas = x_meas_raw[:, 0].detach().cpu().numpy()
        y_meas_np = y_meas.detach().cpu().numpy()
        if y_meas_np.ndim > 1:
            Dy_meas_np = y_meas_np[:, 1]
            y_meas_np  = y_meas_np[:, 0]
    else:
        x_meas = None
        y_meas_np = None

    # ----------------------------------------------------------
    # Errors
    # ----------------------------------------------------------
    abs_err_u  = np.abs(u_pred_np  - u_true_np)
    abs_err_Du = np.abs(Du_pred_np - Du_true_np)

    # ----------------------------------------------------------
    # Save all plotted data
    # ----------------------------------------------------------
    np.save(path_prefix + "_x.npy", x_val)

    np.save(path_prefix + "_u_pred.npy",  u_pred_np)
    np.save(path_prefix + "_u_true.npy",  u_true_np)
    np.save(path_prefix + "_Du_pred.npy", Du_pred_np)
    np.save(path_prefix + "_Du_true.npy", Du_true_np)

    np.save(path_prefix + "_u_abs_error.npy",  abs_err_u)
    np.save(path_prefix + "_Du_abs_error.npy", abs_err_Du)

    if x_meas is not None:
        np.save(path_prefix + "_x_meas.npy", x_meas)
        np.save(path_prefix + "_u_meas.npy", y_meas_np)

    # ----------------------------------------------------------
    # 2) Extract kappa
    # ----------------------------------------------------------
    kappa_est = None
    if hasattr(model, "inverse_params") and len(model.inverse_params) > 0:
        try:
            kappa_est = float(model.inverse_params[0].detach().cpu().item())
        except Exception:
            pass

    # ----------------------------------------------------------
    # 3) Build figure (4 panels)
    # ----------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(18, 8), sharex=True)
    axes = axes.flatten()

    ax_u     = axes[0]
    ax_uerr  = axes[1]
    ax_Du    = axes[2]
    ax_Duerr = axes[3]

    # ---- Panel 0: u(x)
    if x_meas is not None:
        ax_u.scatter(x_meas, y_meas_np, s=25, color="r", edgecolors="k", label="data")

    ax_u.plot(x_val, u_true_np, 'r-', linewidth=6, label='True u', alpha=0.4)
    ax_u.plot(x_val, u_pred_np, 'k--', linewidth=2.0, label='Predicted u', alpha=1.0)

    ax_u.set_title(r"$u(x)$")
    ax_u.set_ylabel(r"$u$")
    ax_u.grid(True, alpha=0.3)
    ax_u.legend()

    if kappa_est is not None:
        ax_u.text(
            0.02, 0.95,
            f"$\\hat{{\\kappa}}={kappa_est:.4f}$",
            transform=ax_u.transAxes,
            va="top",
            bbox=dict(fc="white", ec="gray", alpha=0.9),
        )

    # ---- Panel 1: |u error|
    ax_uerr.plot(x_val, abs_err_u, 'k-', linewidth=2)
    ax_uerr.set_title(r"$|u_{\mathrm{pred}} - u_{\mathrm{true}}|$")
    ax_uerr.set_ylabel("abs error")
    ax_uerr.grid(True, alpha=0.3)

    # ---- Panel 2: Du(x)
    ax_Du.plot(x_val, Du_true_np, 'r-', linewidth=6, label='True Du', alpha=0.4)
    ax_Du.plot(x_val, Du_pred_np, 'k--', linewidth=2.0, label='Predicted Du', alpha=1.0)

    ax_Du.set_title(r"$Du(x)$")
    ax_Du.set_ylabel(r"$Du$")
    ax_Du.grid(True, alpha=0.3)
    ax_Du.legend()

    # ---- Panel 3: |Du error|
    ax_Duerr.plot(x_val, abs_err_Du, 'k-', linewidth=2)
    ax_Duerr.set_title(r"$|Du_{\mathrm{pred}} - Du_{\mathrm{true}}|$")
    ax_Duerr.set_ylabel("abs error")
    ax_Duerr.grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel(r"$x$")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
            
    fig.tight_layout()

    # Save both PNG and PDF
    fig.savefig(path_prefix + "_ALL.png", dpi=300)
    fig.savefig(
        path_prefix + "_ALL.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    plt.close(fig)


# ==========================================================
#  plot all nodes and edges and mark the selected one)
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
        print("No units found to plot.")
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

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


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

# ==========================================================
# Reporting (show all edges and mark the selected one)
# ==========================================================
def report_selected_primitives(model, unit_alive_threshold: float = 0.5):
    """
    Textual mirror of plot_alpha_grid_all_units_with_edge_conf.

    For each unit, prints:
      block B unit U: [e0_prim, e1_prim, e2_prim] --> selected edge e_k, prim 'name'
          - UNIT Alive/Killed (prob = 0.48)

    - Uses phi.gates_soft if present (pre-snap logits), else phi.gates.
    - Edge confidence = max softmax(logits) over primitives (same as plot).
    """
    lib = list(model.lib_names)
    log_print("\n[Symbolic Audit] Edge primitives per unit (mark selected, with unit kill status):")

    for bi, block in enumerate(model.blocks):

        # unit alive flags + probabilities
        unit_probs = None
        unit_alive_flags = None
        if hasattr(block, "unit_logit") and block.unit_logit is not None:
            logits_u = block.unit_logit.detach().cpu().view(-1)
            unit_probs = torch.sigmoid(logits_u).numpy()           # <-- NEW: store probability
            unit_alive_flags = unit_probs > unit_alive_threshold   # bool

        edge_idx = 0
        for uj in range(block.hidden_units):
            edge_prims = []
            edge_confs = []

            for e in range(block.edges_per_unit):
                phi_e = block.phi[edge_idx]

                # --- use pre-snap logits if available ---
                if hasattr(phi_e, "gates_soft") and phi_e.gates_soft is not None:
                    gates = phi_e.gates_soft.detach().cpu()
                else:
                    gates = phi_e.gates.detach().cpu()

                alpha_vec = torch.softmax(gates, dim=0)
                k = int(torch.argmax(alpha_vec).item())
                prim_name = lib[k]
                edge_prims.append(prim_name)

                edge_confs.append(float(alpha_vec.max().item()))
                edge_idx += 1

            # selected edge (highest confidence)
            edge_confs_arr = np.array(edge_confs, dtype=float)
            sel_edge = int(np.argmax(edge_confs_arr))
            selected_prim = edge_prims[sel_edge]

            # ---------- unit alive / killed + prob ----------
            if unit_alive_flags is not None:
                alive = bool(unit_alive_flags[uj])
                status = "Alive" if alive else "Killed"
                prob = float(unit_probs[uj])          # <-- NEW
                status_str = f"- UNIT {status} (prob = {prob:.2f})"
            else:
                status_str = "- UNIT Alive"

            # Mark selected primitive with a star for clarity
            edge_prims_marked = [
                f"{name}*" if e == sel_edge else name
                for e, name in enumerate(edge_prims)
            ]

            log_print(
                f"  block {bi} unit {uj:02d}: {edge_prims_marked} "
                f"--> selected edge e_{sel_edge}, prim '{selected_prim}' "
                f"{status_str}"
            )


def report_selected_primitives1(model, unit_alive_threshold: float = 0.5):
    """
    Textual mirror of plot_alpha_grid_all_units_with_edge_conf.

    For each unit, prints:
      block B unit U: [e0_prim, e1_prim, e2_prim] --> selected edge e_k, prim 'name' - UNIT Alive/Killed

    - Uses phi.gates_soft if present (pre-snap logits), else phi.gates.
    - Edge confidence = max softmax(logits) over primitives (same as plot).
    """
    lib = list(model.lib_names)
    log_print("\n[Symbolic Audit] Edge primitives per unit (mark selected, with unit kill status):")

    for bi, block in enumerate(model.blocks):
        # unit alive flags
        unit_alive_flags = None
        if hasattr(block, "unit_logit") and block.unit_logit is not None:
            logits_u = block.unit_logit.detach().cpu().view(-1)
            probs_u = torch.sigmoid(logits_u)
            unit_alive_flags = probs_u > unit_alive_threshold  # bool

        edge_idx = 0
        for uj in range(block.hidden_units):
            edge_prims = []
            edge_confs = []

            for e in range(block.edges_per_unit):
                phi_e = block.phi[edge_idx]

                # --- use pre-snap logits if available ---
                if hasattr(phi_e, "gates_soft") and phi_e.gates_soft is not None:
                    gates = phi_e.gates_soft.detach().cpu()
                else:
                    gates = phi_e.gates.detach().cpu()

                alpha_vec = torch.softmax(gates, dim=0)  # [num_prims]
                k = int(torch.argmax(alpha_vec).item())
                prim_name = lib[k]
                edge_prims.append(prim_name)

                conf = float(alpha_vec.max().item())
                edge_confs.append(conf)

                edge_idx += 1

            edge_confs_arr = np.array(edge_confs, dtype=float)
            sel_edge = int(np.argmax(edge_confs_arr))
            selected_prim = edge_prims[sel_edge]

            # unit status
            if unit_alive_flags is not None and uj < len(unit_alive_flags):
                alive = bool(unit_alive_flags[uj].item())
                status = "Alive" if alive else "Killed"
            else:
                status = "Alive"

            # pretty-print: mark the selected edge with a star
            edge_prims_marked = []
            for e, name in enumerate(edge_prims):
                if e == sel_edge:
                    edge_prims_marked.append(f"{name}*")
                else:
                    edge_prims_marked.append(name)

            log_print(
                f"  block {bi} unit {uj:02d}: {edge_prims_marked} "
                f"--> selected edge e_{sel_edge}, prim '{selected_prim}' - UNIT {status}"
            )


# ==========================================================
# Faithful symbolic evaluator (matches trained model)
# ==========================================================
def _eval_one_primitive(kind, gamma, beta, amp, bias, s):
    z = gamma * s + beta
    
    y = PrimitiveLibrary.apply(kind, z)
    
    return amp * y + bias

@torch.no_grad()
def eval_symbolic_selected(model, X):
    """
    Faithfully evaluate the network using:
      - block.edge_mask if present (one edge per unit),
      - argmax primitive per active edge,
      - that primitive's (gamma,beta,amp,bias),
      - block.post transforms and residuals,
      - final readout,
      - AND per-unit kill gates via unit_logit.

    This should numerically match model(X) once:
      - edge_mask is frozen,
      - primitive gates and unit logits are snapped.
    """
    device = X.device
    H = None  # running hidden state

    for bi, block in enumerate(model.blocks):
        unit_outputs = []
        edge_index = 0

        # --- unit gates (kill / alive) ---
        has_unit_gates = hasattr(block, "unit_logit") and (block.unit_logit is not None)
        if has_unit_gates:
            unit_gate_probs = torch.sigmoid(block.unit_logit).detach().cpu().numpy()
        else:
            unit_gate_probs = None

        # --- edge mask (frozen architecture) ---
        has_edge_mask = hasattr(block, "edge_mask") and (block.edge_mask is not None)

        for j in range(block.hidden_units):
            # ----- check if this unit is killed -----
            unit_killed = False
            gate_prob = None
            if unit_gate_probs is not None:
                gate_prob = unit_gate_probs[j]
                unit_killed = gate_prob <= 0.5

            if unit_killed:
                Xin = X if H is None else H
                N = Xin.shape[0]
                unit_outputs.append(torch.zeros(N, 1, device=device))
                # still advance edge_index to keep phi alignment
                edge_index += block.edges_per_unit
                continue

            # ----- choose edge for this unit -----
            if has_edge_mask:
                # use frozen architecture
                mask_row = block.edge_mask[j].detach().cpu().numpy()
                active_edges = np.where(mask_row >= 0.5)[0]
                if len(active_edges) == 0:
                    # all edges masked off -> treat as killed
                    Xin = X if H is None else H
                    N = Xin.shape[0]
                    unit_outputs.append(torch.zeros(N, 1, device=device))
                    edge_index += block.edges_per_unit
                    continue
                e_star = int(active_edges[0])
            else:
                # fallback: recompute best edge from primitive confidences
                confs = []
                for e in range(block.edges_per_unit):
                    phi_e = block.phi[edge_index + e]
                    confs.append(torch.max(torch.softmax(phi_e.gates, dim=0)).item())
                e_star = int(np.argmax(confs))

            # ----- selected primitive on that edge -----
            phi = block.phi[edge_index + e_star]
            k_star = int(torch.argmax(phi.gates).item())
            prim = phi.prims[k_star]
            kind = prim.kind
            gamma = float(3.0 * torch.tanh(prim.gamma_raw).item())
            beta  = float(1.0 * torch.tanh(prim.beta_raw ).item())
            amp   = float(3.0 * torch.tanh(prim.amp_raw  ).item())
            bias  = float(1.0 * torch.tanh(prim.bias_raw ).item())

            # linear projection feeding that edge
            Xin = X if H is None else H
            s = Xin @ block.proj_w[j, e_star, :].to(device).unsqueeze(-1) + block.proj_b[j, e_star].to(device)
            s = s.squeeze(-1)  # [N]

            y = _eval_one_primitive(kind, gamma, beta, amp, bias, s)  # [N]
            unit_outputs.append(y.unsqueeze(1))

            edge_index += block.edges_per_unit

        # concat across units and apply post + residual
        U = torch.cat(unit_outputs, dim=1)  # [N, hidden_units]
        H_post = block.post(U)
        if (H is not None) and (H.shape == H_post.shape) and getattr(block, "residual", True):
            H = H + H_post
        else:
            H = H_post

    # final readout
    y = model.readout(H)
    return y

def post_training_analysis(model: "SymbolicKAN", Xval: torch.Tensor, Yval: torch.Tensor | None, run_dir: str):
    log_print("\n=== Post-Training Symbolic Audit ===")

    # ---------------------------------------
    # Edge primitives per unit + unit status
    # ---------------------------------------
    log_print("\n[Symbolic Audit] Edge primitives per unit (mark selected, with unit kill status):")

    # Infer input dimension for pretty-printing
    try:
        in_dim = model.blocks[0].proj_w.shape[2]
    except Exception:
        in_dim = 1

    base_input_names = ["x", "y", "z", "t"]
    if in_dim <= len(base_input_names):
        input_names = base_input_names[:in_dim]
    else:
        extra = [f"x{i+1}" for i in range(len(base_input_names), in_dim)]
        input_names = base_input_names + extra

    for bi, block in enumerate(model.blocks):
        names = block.phi[0].lib_names
        edge_base = 0

        # unit gates
        has_unit_gates = hasattr(block, "unit_logit") and (block.unit_logit is not None)
        if has_unit_gates:
            unit_probs = torch.sigmoid(block.unit_logit).detach().cpu().numpy()
        else:
            unit_probs = None

        # edge mask
        has_edge_mask = hasattr(block, "edge_mask") and (block.edge_mask is not None)

        for uj in range(block.hidden_units):
            edge_prims = []
            confs = []

            for e in range(block.edges_per_unit):
                phi_e = block.phi[edge_base + e]
                k = int(torch.argmax(phi_e.gates.detach().cpu()))
                edge_prims.append(names[k])
                confs.append(torch.max(torch.softmax(phi_e.gates, dim=0)).item())
            confs = np.array(confs, dtype=float)

            # selected edge: prefer edge_mask, else conf-based
            if has_edge_mask:
                mask_row = block.edge_mask[uj].detach().cpu().numpy()
                active_edges = np.where(mask_row >= 0.5)[0]
                if len(active_edges) > 0:
                    e_star = int(active_edges[0])
                else:
                    e_star = int(np.argmax(confs))
            else:
                e_star = int(np.argmax(confs))

            selected_name = edge_prims[e_star]

            # unit status
            if unit_probs is not None:
                prob = unit_probs[uj]
                status = "Alive" if prob > 0.5 else "Killed"
                status_str = f" - UNIT {status} (gate={prob:.2f})"
            else:
                status_str = ""

            # mark selected edge with a star
            marked = []
            for e, name in enumerate(edge_prims):
                if e == e_star:
                    marked.append(f"{name}*")
                else:
                    marked.append(name)

            log_print(
                f"  block {bi} unit {uj:02d}: {marked} --> selected: '{selected_name}'{status_str}"
            )
            edge_base += block.edges_per_unit

    # ---------------------------------------
    # Dominant primitive & params per unit
    # ---------------------------------------
    for bi, block in enumerate(model.blocks):
        log_print(f"\n[Symbolic Audit] Dominant primitive & params — Layer {bi}:")
        H_units = block.hidden_units
        E = block.edges_per_unit

        has_unit_gates = hasattr(block, "unit_logit") and (block.unit_logit is not None)
        if has_unit_gates:
            unit_probs = torch.sigmoid(block.unit_logit).detach().cpu().numpy()
        else:
            unit_probs = None

        has_edge_mask = hasattr(block, "edge_mask") and (block.edge_mask is not None)

        for j in range(H_units):
            # choose edge e_star
            if has_edge_mask:
                mask_row = block.edge_mask[j].detach().cpu().numpy()
                active_edges = np.where(mask_row >= 0.5)[0]
                if len(active_edges) > 0:
                    e_star = int(active_edges[0])
                else:
                    # degenerate: all masked -> fall back to conf
                    conf_list = []
                    edge_base = j * E
                    for e in range(E):
                        conf_list.append(torch.max(torch.softmax(block.phi[edge_base + e].gates, dim=0)).item())
                    e_star = int(np.argmax(conf_list))
            else:
                conf_list = []
                edge_base = j * E
                for e in range(E):
                    conf_list.append(torch.max(torch.softmax(block.phi[edge_base + e].gates, dim=0)).item())
                e_star = int(np.argmax(conf_list))

            edge_base = j * E
            phi = block.phi[edge_base + e_star]
            k_star = int(torch.argmax(phi.gates).item())

            prim = phi.prims[k_star]
            kind = prim.kind
            gamma = float(3.0 * torch.tanh(prim.gamma_raw).item())
            beta  = float(1.0 * torch.tanh(prim.beta_raw ).item())
            amp   = float(3.0 * torch.tanh(prim.amp_raw  ).item())
            bias  = float(1.0 * torch.tanh(prim.bias_raw ).item())

            # argument variable string
            if bi == 0 and hasattr(block, "proj_w"):
                # first block: in terms of original inputs
                try:
                    w_vec = block.proj_w[j, e_star, :].detach().cpu().numpy()
                    terms = []
                    for d, coef in enumerate(w_vec):
                        if abs(coef) < 1e-6:
                            continue
                        name = input_names[d] if d < len(input_names) else f"x{d+1}"
                        terms.append(f"{coef:+.3f}*{name}")
                    if terms:
                        var_str = "(" + " ".join(terms) + ")"
                    else:
                        var_str = input_names[0] if input_names else "x"
                except Exception:
                    var_str = "x"
            else:
                # inner blocks: in terms of previous hidden units
                try:
                    w_vec = block.proj_w[j, e_star, :].detach().cpu().numpy()
                    prev_names = [f"h^{bi}_{k+1}" for k in range(len(w_vec))]
                    terms = []
                    for d, coef in enumerate(w_vec):
                        if abs(coef) < 1e-6:
                            continue
                        terms.append(f"{coef:+.3f}*{prev_names[d]}")
                    if terms:
                        var_str = "(" + " ".join(terms) + ")"
                    else:
                        var_str = f"h^{bi}_{j+1}"
                except Exception:
                    var_str = f"h^{bi}_{j+1}"

            # tex/text strings for primitive
            _, _, func = PrimitiveLibrary.primitive_params_to_str(
                kind, gamma, beta, amp, bias, var_str
            )

            # unit status
            if unit_probs is not None:
                prob = unit_probs[j]
                status = "Alive" if prob > 0.5 else "Killed"
                status_str = f" - UNIT {status} (gate={prob:.2f})"
            else:
                status_str = ""

            layer_idx = bi + 1
            unit_idx  = j + 1
            unit_name = f"h^{layer_idx}_{unit_idx}"
            log_print(
                f"  unit {j:02d} (edge {e_star}): {kind}, "
                f"gamma={gamma:+.3f}, beta={beta:+.3f}, amp={amp:+.3f}, bias={bias:+.3f}  "
                f"->  {unit_name}(·) = {func}{status_str}"
            )

    # ------------- Fit metrics (faithful evaluator) -------------
    model.eval()
    with torch.no_grad():
        y_model, _, _, _ = model(Xval)
        y_sym = eval_symbolic_selected(model, Xval)

    def metrics(yhat, yref):
        mse = torch.mean((yhat - yref)**2).item()
        mae = torch.mean(torch.abs(yhat - yref)).item()
        ybar = torch.mean(yref).item()
        ss_res = torch.sum((yref - yhat)**2).item()
        ss_tot = torch.sum((yref - ybar)**2).item()
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return mse, mae, r2

    if Yval is not None:
        mse_m, mae_m, r2_m = metrics(y_model, Yval)
        mse_s, mae_s, r2_s = metrics(y_sym,   Yval)
        log_print("\nValidation metrics vs. ground truth:")
        log_print(f"  Model  : MSE={mse_m:.3e}, MAE={mae_m:.3e}, R^2={r2_m:.4f}")
        log_print(f"  Symbol : MSE={mse_s:.3e}, MAE={mae_s:.3e}, R^2={r2_s:.4f}")

    mse_sym_vs_model, mae_sym_vs_model, r2_sym_vs_model = metrics(y_sym, y_model)
    log_print("\nAgreement of symbolic reconstruction with the neural model:")
    log_print(f"  Symbol vs Model: MSE={mse_sym_vs_model:.3e}, MAE={mae_sym_vs_model:.3e}, R^2={r2_sym_vs_model:.4f}")
    log_print("=== End of Symbolic Audit ===\n")



@torch.no_grad()
def _selected_primitive_and_proj(block, unit_idx):
    """
    Return (kind, gamma,beta,amp,bias, e_star, w_vec, b_edge)
    for the selected edge+primitive of a unit.

    Preference:
      - If block.edge_mask exists and has an active edge for this unit, use that.
      - Otherwise, fall back to best-confidence edge (max over softmax(gates)).
    """
    E = block.edges_per_unit
    has_edge_mask = hasattr(block, "edge_mask") and (block.edge_mask is not None)

    # --- choose edge e_star ---
    if has_edge_mask:
        mask_row = block.edge_mask[unit_idx].detach().cpu().numpy()
        active_edges = np.where(mask_row >= 0.5)[0]
        if len(active_edges) > 0:
            e_star = int(active_edges[0])
        else:
            # degenerate: all edges masked off -> fall back
            confs = []
            edge_base = unit_idx * E
            for e in range(E):
                phi_e = block.phi[edge_base + e]
                confs.append(torch.max(torch.softmax(phi_e.gates, dim=0)).item())
            e_star = int(np.argmax(confs))
    else:
        confs = []
        edge_base = unit_idx * E
        for e in range(E):
            phi_e = block.phi[edge_base + e]
            confs.append(torch.max(torch.softmax(phi_e.gates, dim=0)).item())
        e_star = int(np.argmax(confs))

    edge_base = unit_idx * E
    phi = block.phi[edge_base + e_star]
    k_star = int(torch.argmax(phi.gates).item())
    prim = phi.prims[k_star]
    kind = prim.kind
    gamma = float(3.0 * torch.tanh(prim.gamma_raw).item())
    beta  = float(1.0 * torch.tanh(prim.beta_raw ).item())
    amp   = float(3.0 * torch.tanh(prim.amp_raw  ).item())
    bias  = float(1.0 * torch.tanh(prim.bias_raw ).item())
    w_vec = block.proj_w[unit_idx, e_star, :].detach().cpu().numpy().copy()
    b_edg = float(block.proj_b[unit_idx, e_star].item())
    return kind, gamma, beta, amp, bias, e_star, w_vec, b_edg


def export_symbolic_equation_KART(model, var="x"):
    """
    Returns a dict with:
      - 'compositional_tex' : LaTeX formula in terms of original input(s) (fully composed)
      - 'compositional_txt' : same in plain text
      - 'expanded_tex'      : same as compositional_tex for now
      - 'expanded_txt'      : same as compositional_txt for now

    Final f(...) is the sum of last-layer units (Kolmogorov–Arnold style),
    optionally plus a scalar bias.

    NOTE: Units with gate_prob <= 0.5 (via unit_logit) are treated as identically zero.
    """
    freeze_gates_argmax(model)

    # determine input dimension
    in_dim = model.blocks[0].proj_w.shape[2]
    if in_dim == 1:
        input_names = (var,)
    else:
        input_names = tuple("xyzt"[:in_dim])

    prev_exprs_tex = list(input_names)
    prev_exprs_txt = list(input_names)

    # traverse blocks
    for li, blk in enumerate(model.blocks, start=1):
        H = blk.hidden_units

        new_exprs_tex = []
        new_exprs_txt = []

        # unit gates
        has_unit_gates = hasattr(blk, "unit_logit") and (blk.unit_logit is not None)
        if has_unit_gates:
            unit_probs = torch.sigmoid(blk.unit_logit).detach().cpu().numpy()
        else:
            unit_probs = None

        for j in range(H):
            # killed unit?
            if unit_probs is not None:
                gate_prob = unit_probs[j]
                unit_killed = gate_prob <= 0.5
            else:
                gate_prob = None
                unit_killed = False

            if unit_killed:
                new_exprs_tex.append("0")
                new_exprs_txt.append("0")
                continue

            # selected primitive & projection (edge_mask-aware)
            kind, g, b, a, bo, e_star, w_vec, b_edge = _selected_primitive_and_proj(blk, j)

            coeffs = [float(w) for w in w_vec]
            s_tex_terms = []
            s_txt_terms = []

            for c, expr_tex, expr_txt in zip(coeffs, prev_exprs_tex, prev_exprs_txt):
                if abs(c) < 1e-12:
                    continue
                if s_tex_terms:
                    s_tex_terms.append(f"{_plus(c)}\\,{expr_tex}")
                    s_txt_terms.append(f" {_plus(c)}*({expr_txt})")
                else:
                    s_tex_terms.append(f"{_fnum(c)}\\,{expr_tex}")
                    s_txt_terms.append(f"{_fnum(c)}*({expr_txt})")

            if not s_tex_terms:
                s_tex = "0"
                s_txt = "0"
            else:
                s_tex = " ".join(s_tex_terms)
                s_txt = "".join(s_txt_terms)

            if abs(b_edge) > 1e-12:
                sign = "+" if b_edge >= 0 else ""
                if s_tex == "0":
                    s_tex = _fnum(b_edge)
                    s_txt = _fnum(b_edge)
                else:
                    s_tex = f"{s_tex}{sign}{_fnum(b_edge)}"
                    s_txt = f"{s_txt} {sign}{_fnum(b_edge)}"

            # primitive output
            _, _, func_latex = PrimitiveLibrary.primitive_to_tex(
                kind, g, b, a, bo, var=s_tex
            )
            _, _, func_text = PrimitiveLibrary.primitive_params_to_str(
                kind, g, b, a, bo, var=s_txt
            )

            new_exprs_tex.append(func_latex)
            new_exprs_txt.append(func_text)

        prev_exprs_tex = new_exprs_tex
        prev_exprs_txt = new_exprs_txt

    # readout: sum of last-layer units (+ bias if present)
    b_param = getattr(model.readout, "bias", None)
    if b_param is not None:
        b_r = float(b_param.detach().cpu().numpy().reshape(-1)[0])
    else:
        b_r = 0.0

    if prev_exprs_tex:
        y_tex = " + ".join(f"{expr}" for expr in prev_exprs_tex)
        y_txt = " + ".join(f"{expr}" for expr in prev_exprs_txt)
    else:
        y_tex = "0"
        y_txt = "0"

    if abs(b_r) > 1e-12:
        sign = "+" if b_r >= 0 else ""
        y_tex = f"{y_tex}{sign}{_fnum(b_r)}"
        y_txt = f"{y_txt} {sign}{_fnum(b_r)}"

    if in_dim == 1:
        arg_str = var
    else:
        arg_str = ",".join(input_names)

    compositional_tex = f"\\boxed{{\\;\\hat f({arg_str}) = {y_tex}\\;}}"
    compositional_txt = f"f({arg_str}) = {y_txt}"

    expanded_tex = compositional_tex
    expanded_txt = compositional_txt

    return {
        "compositional_tex": compositional_tex,
        "compositional_txt": compositional_txt,
        "expanded_tex": expanded_tex,
        "expanded_txt": expanded_txt,
    }



@torch.no_grad()
def _fnum(v, tol=1e-12):
    if abs(v) < tol: return "0"
    s = f"{v:.6g}"
    return s
    

def _plus(v):
    return ("+" if v>=0 else "") + _fnum(v)
def save_symbolic_equation(model, run_dir, var="x"):
    #sym = export_symbolic_equation(model, var=var)
    sym = export_symbolic_equation_KART(model, var=var)
    tex_path = os.path.join(run_dir, "equation.tex")
    txt_path = os.path.join(run_dir, "equation.txt")
    with open(tex_path, "w") as f:
        f.write(sym["compositional_tex"] + "\n")
        if sym["expanded_tex"] is not None:
            f.write("\n% Single-block explicit form:\n")
            f.write(sym["expanded_tex"] + "\n")
    with open(txt_path, "w") as f:
        f.write(sym["compositional_txt"] + "\n")
        if sym["expanded_txt"] is not None:
            f.write("\n# Single-block explicit form:\n")
            f.write(sym["expanded_txt"] + "\n")

    # Derive a human-readable argument string y(x) or y(x,y,...) based on model input dim
    try:
        in_dim = model.blocks[0].proj_w.shape[2]
        if in_dim == 1:
            arg_str = var
        else:
            arg_str = ",".join("xyzw"[:in_dim])
    except Exception:
        # Fallback to single-variable label if anything goes wrong
        arg_str = var

    print("\n=== Symbolic equation (compositional) ===")
    print(sym["compositional_txt"])
    if sym["expanded_txt"] is not None:
        print(f"\n=== Explicit y({arg_str}) (single-block) ===")
        print(sym["expanded_txt"])
        
    # Add symbolic function to train.log
    try:
        log_path = os.path.join(run_dir, "train.log")
        with open(log_path, "a") as flog:
            flog.write("\n# === Symbolic Equation (compositional form) ===\n")
            flog.write(sym["compositional_txt"] + "\n")
            if sym["expanded_txt"] is not None:
                flog.write(f"\n# === Explicit y({arg_str}) (single-block) ===\n")
                flog.write(sym["expanded_txt"] + "\n")
        print(f"Appended symbolic function to {log_path}")
    except Exception as e:
        print(f"[WARN] Could not append symbolic equation to log: {e}")
        
    return tex_path, txt_path


@torch.no_grad()
def freeze_gates_argmax(model):
    """
    Snap primitive-gate logits on each edge to a hard argmax:
      - sets all logits to -8 except the winner, which is set to +8.

    This makes symbolic export fully deterministic, even if gates were
    not already snapped beforehand.
    """
    for blk in model.blocks:
        if not hasattr(blk, "phi"):
            continue
        for edge in blk.phi:
            if not hasattr(edge, "gates") or edge.gates is None:
                continue
            k = int(torch.argmax(edge.gates))
            edge.gates[:] = -8.0
            edge.gates[k] = 8.0




# =============================
# 1D KART Visualizer (edge_mask + unit gates aware)
# =============================
import numpy as np, torch, matplotlib.pyplot as plt, networkx as nx

class KANVisualizer:
    """
    Draws a layered graph (inputs → blocks → output) for a trained Symbolic-KAN.
    - Node size ∝ unit importance (readout-weight backprop through post layers,
      modulated by unit gates if present).
    - Edge width ∝ connection magnitude (proj/post/readout), optionally modulated
      by gate confidence and unit kill gates.
    - Annotates each unit with its selected primitive (via edge_mask if present,
      otherwise via gates argmax) and Alive/Killed status.

    Works for any input dimension (1D/2D/3D/...).
    """

    def __init__(self, gate_blend=0.0, min_edge=1e-8):
        """
        gate_blend in [0,1]: blend structural weight with edge gate confidence.
          0.0 -> widths purely from structural weight magnitudes
          1.0 -> multiply by max softmax(gates) inside unit
        """
        self.gate_blend = float(gate_blend)
        self.min_edge = float(min_edge)

    # ---------- helpers ----------
    @staticmethod
    def _to_np(t):
        return t.detach().cpu().numpy()

    @staticmethod
    def _softmax_np(x):
        x = np.asarray(x, dtype=float)
        x = x - x.max()
        e = np.exp(x)
        s = e.sum()
        return e / (s + 1e-12)

    @staticmethod
    def _norm_range(x, lo=0.5, hi=6.0):
        x = np.asarray(x, float)
        if x.size == 0:
            return x
        mn, mx = x.min(), x.max()
        if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn + 1e-12:
            return np.full_like(x, (lo + hi) / 2.0)
        return lo + (x - mn) * (hi - lo) / (mx - mn)

    def _compute_unit_importance(self, model):
        """
        Back-propagate readout magnitudes through each block's post weight (|.|).
        Returns list length L, each [H] (importance per unit per block).

        NOTE: This is purely structural (readout/post); unit gates are applied
        later when setting node sizes and edge widths.
        """
        L = len(model.blocks)
        Wout = self._to_np(getattr(model.readout, 'weight'))
        Wout = Wout.reshape(-1)  # [H_last]
        imp = np.abs(Wout)
        imps = [None] * L
        imps[-1] = imp.copy()

        # propagate importance backward through post layers
        for li in range(L - 2, -1, -1):
            post = model.blocks[li + 1].post
            if hasattr(post, 'weight') and post.weight is not None:
                W = self._to_np(post.weight)  # [H, H]
            else:
                # Identity post (KART-style): use I
                H = model.blocks[li + 1].hidden_units
                W = np.eye(H, dtype=float)

            # include residual if present
            if getattr(model.blocks[li + 1], 'residual', False):
                H = W.shape[0]
                W = W + np.eye(H, dtype=W.dtype)

            imp = np.abs(imp @ W)  # push to previous block units
            imps[li] = imp.copy()
        return imps

    def _edge_confidence(self, block, unit_idx):
        """
        For a given unit j in 'block', return:
          scores[E] = max softmax(gates) per edge
          e_star    = selected edge index for architecture
          prim_name = selected primitive name on e_star

        Preference:
          - If block.edge_mask exists and has an active edge for this unit,
            use that edge as e_star.
          - Otherwise, use argmax over scores (max primitive prob per edge).
        """
        E = block.edges_per_unit
        base = unit_idx * E
        scores = []

        # primitive gate scores per edge
        for e in range(E):
            g = self._to_np(block.phi[base + e].gates)  # [M]
            p = self._softmax_np(g)
            scores.append(p.max())
        scores = np.array(scores, float) if E > 0 else np.zeros(0, float)

        # use edge_mask if present
        has_edge_mask = hasattr(block, "edge_mask") and (block.edge_mask is not None)
        if has_edge_mask and E > 0:
            mask_row = block.edge_mask[unit_idx].detach().cpu().numpy()
            active_edges = np.where(mask_row >= 0.5)[0]
            if len(active_edges) > 0:
                e_star = int(active_edges[0])
            else:
                e_star = int(np.argmax(scores)) if E > 0 else 0
        else:
            e_star = int(np.argmax(scores)) if E > 0 else 0

        if E > 0:
            g_star = self._to_np(block.phi[base + e_star].gates)
            k_star = int(np.argmax(g_star))
            prim_name = block.phi[base + e_star].prims[k_star].kind
        else:
            prim_name = "NA"

        return scores, e_star, prim_name

    # ---------- main drawing ----------
    def draw(self, model, out_path="KAN_architecture.png", title=None):
        model.eval()
        L = len(model.blocks)
        if L == 0:
            raise RuntimeError("Model has no blocks; cannot visualize.")

        # infer dims
        in_dim = model.blocks[0].proj_w.shape[2]

        # compute unit importance per block (structural)
        imp_blocks = self._compute_unit_importance(model)

        # init graph
        G = nx.DiGraph()
        pos, labels, sizes, colors = {}, {}, {}, {}
        xgap, ygap = 2.6, 1.0

        # Input nodes
        input_names = ["x", "y", "z", "t"] + [f"x{i+1}" for i in range(5, in_dim + 1)]
        for d in range(in_dim):
            n = f"in{d+1}"
            G.add_node(n)
            pos[n] = (0.0, -d * ygap)
            labels[n] = input_names[d] if d < len(input_names) else f"x{d+1}"
            sizes[n] = 1100
            colors[n] = "#e0f7fa"

        # Hidden blocks
        for li in range(L):
            blk = model.blocks[li]
            Hli = blk.hidden_units
            base_sizes = self._norm_range(imp_blocks[li], lo=800, hi=2600)

            # unit gates for this block (if any)
            has_unit_gates = hasattr(blk, "unit_logit") and (blk.unit_logit is not None)
            if has_unit_gates:
                unit_probs = torch.sigmoid(blk.unit_logit).detach().cpu().numpy()
            else:
                unit_probs = None

            y0 = -0.5 * (Hli - 1) * ygap
            for j in range(Hli):
                n = f"h{li+1}_{j+1}"
                G.add_node(n)
                pos[n] = ((li + 1) * xgap, y0 + j * ygap)
                labels[n] = f"h{li+1}_{j+1}"

                # scale node size by gate prob (killed units appear smaller)
                gate_scale = unit_probs[j] if unit_probs is not None else 1.0
                sizes[n] = float(base_sizes[j] * gate_scale)
                colors[n] = "#f3e5f5"

        # Output node
        out_name = "out"
        G.add_node(out_name)
        pos[out_name] = ((L + 1) * xgap, 0.0)
        labels[out_name] = "f(x)" if in_dim == 1 else (f"f({','.join(input_names[:in_dim])})")
        sizes[out_name] = 1600
        colors[out_name] = "#ffe0b2"

        # --------- Edges: inputs -> first block ---------
        blk0 = model.blocks[0]
        # unit gates for block 0
        has_unit_gates0 = hasattr(blk0, "unit_logit") and (blk0.unit_logit is not None)
        if has_unit_gates0:
            unit_probs0 = torch.sigmoid(blk0.unit_logit).detach().cpu().numpy()
        else:
            unit_probs0 = None

        for j in range(blk0.hidden_units):
            scores, e_star, _ = self._edge_confidence(blk0, j)
            gate_conf_weight = 1.0 if self.gate_blend <= 0 else (scores[e_star] ** self.gate_blend)
            gate_prob = unit_probs0[j] if unit_probs0 is not None else 1.0  # kill scaling

            wvec = np.abs(self._to_np(blk0.proj_w[j, e_star, :]))  # [in_dim]
            for d in range(in_dim):
                w = float(wvec[d]) * gate_conf_weight * float(imp_blocks[0][j]) * float(gate_prob)
                if w > self.min_edge:
                    G.add_edge(f"in{d+1}", f"h1_{j+1}", width=w, color="#999999")

        # --------- Edges: block -> block ---------
        for li in range(1, L):
            blk = model.blocks[li]                 # target block
            prev_H = model.blocks[li - 1].hidden_units

            # unit gates for this block
            has_unit_gates = hasattr(blk, "unit_logit") and (blk.unit_logit is not None)
            if has_unit_gates:
                unit_probs = torch.sigmoid(blk.unit_logit).detach().cpu().numpy()
            else:
                unit_probs = None

            for q in range(blk.hidden_units):      # target unit in block li
                scores, e_star, _ = self._edge_confidence(blk, q)
                gate_conf_weight = 1.0 if self.gate_blend <= 0 else (scores[e_star] ** self.gate_blend)
                gate_prob = unit_probs[q] if unit_probs is not None else 1.0

                wvec = np.abs(self._to_np(blk.proj_w[q, e_star, :]))  # [prev_H]

                for j in range(prev_H):           # source unit in block li-1
                    w = float(wvec[j]) * gate_conf_weight * float(imp_blocks[li][q]) * float(gate_prob)
                    if w > self.min_edge:
                        G.add_edge(
                            f"h{li}_{j+1}",        # from block li-1, unit j
                            f"h{li+1}_{q+1}",      # to   block li,   unit q
                            width=w,
                            color="#8888cc"
                        )

        # --------- Edges: last block -> output ---------
        last_blk = model.blocks[-1]
        has_unit_gates_last = hasattr(last_blk, "unit_logit") and (last_blk.unit_logit is not None)
        if has_unit_gates_last:
            unit_probs_last = torch.sigmoid(last_blk.unit_logit).detach().cpu().numpy()
        else:
            unit_probs_last = None

        Wout = np.abs(self._to_np(model.readout.weight).reshape(-1))
        for j, w_raw in enumerate(Wout):
            gate_prob = unit_probs_last[j] if unit_probs_last is not None else 1.0
            w = float(w_raw) * float(gate_prob)
            if w > self.min_edge:
                G.add_edge(f"h{L}_{j+1}", out_name, width=w, color="#4444aa")

        # --------- Draw graph ---------
        fig, ax = plt.subplots(figsize=(max(6, 2 + 2.2 * (L + 1)), 2 + 1.2 * max(model.blocks[0].hidden_units, in_dim)))
        if title:
            ax.set_title(title, fontsize=12)

        widths = [G[u][v]["width"] for u, v in G.edges()]
        widths = self._norm_range(widths, lo=0.6, hi=6.0) if len(widths) else []
        ecolors = [G[u][v].get("color", "#8888cc") for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color=ecolors, arrows=False, alpha=0.9)

        norder = list(G.nodes())
        nx.draw_networkx_nodes(
            G, pos, nodelist=norder,
            node_color=[colors[n] for n in norder],
            node_size=[sizes[n] for n in norder],
            edgecolors="#333333", linewidths=1.2, ax=ax
        )
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, ax=ax)

        # annotate: selected primitive per unit + Alive/Killed status
        for li in range(L):
            blk = model.blocks[li]

            # unit gate probs if available
            has_unit_gates = hasattr(blk, "unit_logit") and (blk.unit_logit is not None)
            if has_unit_gates:
                unit_probs = torch.sigmoid(blk.unit_logit).detach().cpu().numpy()
            else:
                unit_probs = None

            for j in range(blk.hidden_units):
                _, _, prim = self._edge_confidence(blk, j)
                x, y = pos[f"h{li+1}_{j+1}"]

                if unit_probs is not None:
                    p = unit_probs[j]
                    status = "Alive" if p > 0.5 else "Killed"
                    text = f"{prim} ({status})"
                else:
                    text = prim

                ax.text(
                    x + 0.28, y,
                    text,
                    fontsize=8,
                    color="#444",
                    ha="left",
                    va="center"
                )

        ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=220)
        plt.close(fig)
        print(f"[KANVisualizer] Saved architecture to: {out_path}")
# ======================== end KAN Visualizer =======================
