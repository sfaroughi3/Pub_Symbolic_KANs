"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.visualization.solution_plots
Description: Plots of the learned solution against the reference solution:
a dispatcher ``plot_solution`` and three problem-specific plotters
(2D heat maps with .npy export for Laplace/Poisson, the 1D "u and error"
plot for reaction-diffusion, and the four-panel Van der Pol plot).

The plotting logic is taken from the original ``visUtil.py`` (merged from
the Laplace, Van der Pol and reaction-diffusion versions); the reference
solution is passed in as a function (``problem.u_true``).  The only change
is that "saved to" messages go through the run logger.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import numpy as np
import torch

from symkan.utils.logging import log_print
from symkan.visualization.style import plt

__all__ = ["plot_solution", "plot_pde_solution_1d", "plot_pde_solution_2d", "plot_vdp_solution"]


# ==========================================================
# Solution plots: one dispatcher, three problem-specific plotters
# ==========================================================
def plot_solution(problem, model, data, path_prefix):
    """
    Plot the learned solution against the reference solution of `problem`.
    `problem.plot_kind` selects the plotter: "2d" (Laplace/Poisson),
    "1d" (reaction-diffusion) or "vdp" (Van der Pol).
    """
    model.eval()
    if problem.plot_kind == "2d":
        plot_pde_solution_2d(model, problem.u_true, data["x_val"], path_prefix, problem.in_dim)
    elif problem.plot_kind == "1d":
        plot_pde_solution_1d(data["x_val"], data["x_measu"], data["y_measu"],
                             model, path_prefix, problem.u_true,
                             param_name=(problem.param_names[0] if problem.param_names else None))
    elif problem.plot_kind == "vdp":
        plot_vdp_solution(data["x_val"], data["x_measu"], data["y_measu"],
                          model, path_prefix, problem.u_true, vdp_params=problem.true_params)
    else:
        raise ValueError(f"Unknown plot_kind '{problem.plot_kind}'")


def plot_pde_solution_1d(
    Xval_raw,
    x_meas_raw,
    y_meas,
    model,
    path_prefix,
    pde_true_fn,
    param_name=None,
):
    """
    1D PDE plotting (e.g. reaction-diffusion inverse problem).

    Panels:
      (0): u(x) - ground truth, measurement data, prediction, learned parameter annotated
      (1): |u_pred(x) - u_true(x)| (absolute error)

    Inputs
    ------
    Xval_raw   : [N, 1] tensor  (physical coordinates; the network uses them directly)
    x_meas_raw : [N_data, 1] tensor (measurement x in physical domain)
    y_meas     : [N_data, 1] or [N_data] tensor (measurement u data)
    model      : SymbolicKAN model
    path_prefix: string for saved figure names (prefix only)
    pde_true_fn: callable, pde_true_fn(Xraw) -> [N,1] tensor of u_true(x)
    param_name : name of the first inverse parameter for the annotation (optional)
    """

    model.eval()

    # ----------------------------------------------------------
    # 1) Predict u on validation grid
    # ----------------------------------------------------------
    with torch.no_grad():
        u_pred_val, _, _, _ = model(Xval_raw)

    # Ground truth u on validation grid (in physical coords)
    with torch.no_grad():
        u_true_val = pde_true_fn(Xval_raw[:, 0:1])

    # Move to CPU + flatten
    x_val = Xval_raw[:, 0].detach().cpu().numpy()
    u_pred_np = u_pred_val[:, 0].detach().cpu().numpy()
    u_true_np = u_true_val[:, 0].detach().cpu().numpy()

    # Sort by x for smooth lines
    idx = np.argsort(x_val)
    x_val = x_val[idx]
    u_pred_np = u_pred_np[idx]
    u_true_np = u_true_np[idx]

    # Measurement data (can be empty)
    if x_meas_raw is not None and x_meas_raw.numel() > 0:
        x_meas = x_meas_raw[:, 0].detach().cpu().numpy()
        y_meas_np = y_meas.detach().cpu().numpy()
        if y_meas_np.ndim > 1:
            y_meas_np = y_meas_np[:, 0]
    else:
        x_meas = None
        y_meas_np = None

    # Absolute error
    abs_err = np.abs(u_pred_np - u_true_np)

    # ----------------------------------------------------------
    # 2) Extract kappa (inverse parameter) if present
    # ----------------------------------------------------------
    kappa_est = None
    if hasattr(model, "inverse_params") and len(model.inverse_params) > 0:
        try:
            kappa_est = float(model.inverse_params[0].detach().cpu().item())
        except Exception:
            kappa_est = None

    # ----------------------------------------------------------
    # 3) Build figure (2×1)
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharex=True)
    ax_u , ax_err = axes

    # ---------- Panel 1: u(x) ----------
    if x_meas is not None and y_meas_np is not None and x_meas.size > 0:
        ax_u.scatter(
            x_meas,
            y_meas_np,
            s=25,
            alpha=0.7,
            label="measurement data",
            marker="o",
            color="r",
            edgecolors="k",
        )

    ax_u.plot(x_val, u_true_np, lw=2.2, label="u true")
    ax_u.plot(x_val, u_pred_np, lw=2.2, label="u pred")

    ax_u.set_ylabel(r"$u(x)$", fontsize=12)
    ax_u.set_title(r"$u(x)$: truth, data, prediction", fontsize=13)

    ax_u.grid(True, alpha=0.3, linestyle="--", linewidth=0.8)
    for spine in ["top", "right"]:
        ax_u.spines[spine].set_visible(False)
    ax_u.legend(frameon=True, framealpha=0.9, fontsize=10)

    # Annotate the learned parameter
    if kappa_est is not None:
        label = param_name if param_name else "kappa"
        ax_u.text(
            0.02,
            0.95,
            f"{label} (learned) = {kappa_est:.4f}",
            transform=ax_u.transAxes,
            va="top",
            ha="left",
            fontsize=11,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9),
        )

    # ---------- Panel 2: |u_pred - u_true| ----------
    ax_err.plot(x_val, abs_err, lw=2.0)
    ax_err.set_xlabel(r"$x$", fontsize=12)
    ax_err.set_ylabel(r"$|u_{\mathrm{pred}} - u_{\mathrm{true}}|$", fontsize=12)
    ax_err.set_title(r"Absolute error in $u(x)$", fontsize=13)

    ax_err.grid(True, alpha=0.3, linestyle="--", linewidth=0.8)
    for spine in ["top", "right"]:
        ax_err.spines[spine].set_visible(False)

    fig.tight_layout()

    # Save both PNG and PDF
    fig.savefig(path_prefix + "_pde1d_u_and_error.png", dpi=300)
    fig.savefig(
        path_prefix + "_pde1d_u_and_error.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=300,
        transparent=True,
    )
    plt.close(fig)



def plot_pde_solution_2d(
    model,
    pde_true_fn,
    Xraw_example,
    path_prefix,
    in_dim,
    grid_n: int = 100,
    save_data=True,
):
    """
    2D PDE visualization on a grid:  True | Predicted | Error.
    Works for in_dim == 2 and for in_dim >= 3 (slice with the remaining
    coordinates fixed to their mean).  If save_data is True the grid and
    the three fields are also saved as .npy files for later re-plotting.
    """

    model.eval()
    device = Xraw_example.device

    # Fix slice for dims >=3
    if in_dim > 2:
        fixed_vals = Xraw_example[:, 2:].mean(dim=0, keepdim=True)
    else:
        fixed_vals = None

    # bounding box from validation set
    x1_min, x1_max = Xraw_example[:, 0].min(), Xraw_example[:, 0].max()
    x2_min, x2_max = Xraw_example[:, 1].min(), Xraw_example[:, 1].max()

    x1 = torch.linspace(x1_min, x1_max, grid_n, device=device)
    x2 = torch.linspace(x2_min, x2_max, grid_n, device=device)
    X1, X2 = torch.meshgrid(x1, x2, indexing="ij")

    pts = torch.stack([X1.reshape(-1), X2.reshape(-1)], dim=1)
    if in_dim == 2:
        Xgrid_raw = pts
    else:
        Xgrid_raw = torch.cat([pts, fixed_vals.expand(pts.shape[0], -1)], dim=1)

    # The network takes raw (physical) coordinates directly
    Xgrid_net = Xgrid_raw

    # Evaluate
    with torch.no_grad():
        y_pred, _, _, _ = model(Xgrid_net)
        y_true = pde_true_fn(Xgrid_raw)

    yp = y_pred[:, 0].cpu().numpy().reshape(grid_n, grid_n)
    yt = y_true[:, 0].cpu().numpy().reshape(grid_n, grid_n)
    err = yp - yt

    X1n = X1.cpu().numpy()
    X2n = X2.cpu().numpy()

    # Save the data for later plotting
    if save_data:
        # Save the grid coordinates
        np.save(path_prefix + "_X1_grid.npy", X1n)
        np.save(path_prefix + "_X2_grid.npy", X2n)

        # Save the solution fields
        np.save(path_prefix + "_true_solution.npy", yt)
        np.save(path_prefix + "_pred_solution.npy", yp)
        np.save(path_prefix + "_error_solution.npy", err)

        # Optionally save grid dimensions
        grid_info = {'grid_n': grid_n}
        np.save(path_prefix + "_grid_info.npy", grid_info)

        log_print(f"[PDE Data Saved] -> {path_prefix}_*_solution.npy files")


    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    labels = [r"$u_{\mathrm{true}}$", r"$u_{\mathrm{pred}}$", r"$u_{\mathrm{err}}$"]
    fields = [yt, yp, err]

    for ax, Z, lbl in zip(axes, fields, labels):
        im = ax.pcolormesh(X1n, X2n, Z, shading="auto")
        ax.set_title(lbl)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(path_prefix + "_pde_solution.png", dpi=280)
    fig.savefig(path_prefix + "_pde_solution.pdf",format="pdf",bbox_inches="tight",dpi=300,transparent=True)
    plt.close(fig)
    log_print(f"[PDE Plot Saved] -> {path_prefix}_pde_solution.png")


def plot_vdp_solution(
    Xval_raw,
    x_meas_raw,
    y_meas,
    model,
    path_prefix,
    pde_true_fn,
    vdp_params=None,
    save_data=True,
):
    """
    Van der Pol oscillator solution plotting (multi-dimensional visualization).

    Panels:
      (0): x(t) time series - truth, prediction, and data
      (1): y(t) time series - truth, prediction, and data
      (2): Phase portrait (x vs y)
      (3): 3D trajectory (x, y, t)

    Inputs
    ------
    Xval_raw : [N, 1] tensor (physical time coordinates; the network uses them directly)
    x_meas_raw : [N_data, 1] tensor (measurement time points)
    y_meas : [N_data, 2] tensor (measurement [x, y] data)
    model : SymbolicKAN model
    path_prefix: string for saved figure names
    pde_true_fn : callable, pde_true_fn(Xraw) -> [N, 2] tensor of [x_true(t), y_true(t)]
    vdp_params : dict with parameters (optional)
    save_data : bool, if True save computed data to numpy files
    """

    model.eval()

    # ----------------------------------------------------------
    # 1) Predict on validation grid
    # ----------------------------------------------------------
    with torch.no_grad():
        pred_val, _, _, _ = model(Xval_raw)

    # Ground truth on validation grid
    with torch.no_grad():
        true_val = pde_true_fn(Xval_raw)

    # Move to CPU
    t_val = Xval_raw[:, 0].detach().cpu().numpy()
    x_pred = pred_val[:, 0].detach().cpu().numpy()
    y_pred = pred_val[:, 1].detach().cpu().numpy()
    x_true = true_val[:, 0].detach().cpu().numpy()
    y_true = true_val[:, 1].detach().cpu().numpy()

    # Sort by time for smooth plots
    idx = np.argsort(t_val)
    t_val = t_val[idx]
    x_pred = x_pred[idx]
    y_pred = y_pred[idx]
    x_true = x_true[idx]
    y_true = y_true[idx]

    # Measurement data
    if x_meas_raw is not None and x_meas_raw.numel() > 0:
        t_meas = x_meas_raw[:, 0].detach().cpu().numpy()
        if y_meas is not None and y_meas.numel() > 0:
            # Handle both 1D and 2D measurement data
            y_meas_np = y_meas.detach().cpu().numpy()
            if y_meas_np.shape[1] == 2:
                x_meas_data = y_meas_np[:, 0]
                y_meas_data = y_meas_np[:, 1]
            else:
                x_meas_data = y_meas_np
                y_meas_data = np.zeros_like(x_meas_data)
        else:
            t_meas = None
            x_meas_data = None
            y_meas_data = None
    else:
        t_meas = None
        x_meas_data = None
        y_meas_data = None

    # ----------------------------------------------------------
    # 2) Save data if requested (before plotting)
    # ----------------------------------------------------------
    if save_data:
        # Save x-component data
        np.save(path_prefix + "_t_val.npy", t_val)
        np.save(path_prefix + "_x_true.npy", x_true)
        np.save(path_prefix + "_x_pred.npy", x_pred)

        # Save y-component data
        np.save(path_prefix + "_y_true.npy", y_true)
        np.save(path_prefix + "_y_pred.npy", y_pred)

        # Save measurement data if available
        if t_meas is not None:
            np.save(path_prefix + "_t_meas.npy", t_meas)
        if x_meas_data is not None:
            np.save(path_prefix + "_x_meas.npy", x_meas_data)
        if y_meas_data is not None:
            np.save(path_prefix + "_y_meas.npy", y_meas_data)

        # Calculate and save errors
        x_err = np.abs(x_pred - x_true)
        y_err = np.abs(y_pred - y_true)
        phase_err = np.sqrt((x_pred - x_true)**2 + (y_pred - y_true)**2)

        np.save(path_prefix + "_x_err.npy", x_err)
        np.save(path_prefix + "_y_err.npy", y_err)
        np.save(path_prefix + "_phase_err.npy", phase_err)

        # Save combined data in a single file (optional)
        combined_data = {
            't_val': t_val,
            'x_true': x_true,
            'x_pred': x_pred,
            'y_true': y_true,
            'y_pred': y_pred,
            't_meas': t_meas if t_meas is not None else np.array([]),
            'x_meas': x_meas_data if x_meas_data is not None else np.array([]),
            'y_meas': y_meas_data if y_meas_data is not None else np.array([]),
            'x_err': x_err,
            'y_err': y_err,
            'phase_err': phase_err
        }
        np.save(path_prefix + "_all_data.npy", combined_data)

        log_print(f"Data saved to {path_prefix}_*.npy files")

    # ----------------------------------------------------------
    # 3) Extract inverse parameters if present
    # ----------------------------------------------------------
    # learned parameter values (names a, mu, c as in genData.VanDerPolProblem)
    param_info = ""
    if hasattr(model, "inverse_params") and len(model.inverse_params) > 0:
        names = ["a", "mu", "c"] if len(model.inverse_params) == 3 else [f"p{i}" for i in range(len(model.inverse_params))]
        params = [f"{n}={float(p.detach().cpu().item()):.4f}" for n, p in zip(names, model.inverse_params)]
        param_info = ", ".join(params)

    if vdp_params is not None:
        param_title_1 = " (true: " + ", ".join(f"{k}={v}" for k, v in vdp_params.items()) + ")"
    else:
        param_title_1 = ""
    param_title_2 = f" (learned: {param_info})" if param_info else ""

    # ----------------------------------------------------------
    # 4) Create figure with 4 subplots
    # ----------------------------------------------------------
    fig = plt.figure(figsize=(16, 12))

    # 1. Time series plot for x(t)
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(t_val, x_true, 'b-', linewidth=2, label='True x(t)', alpha=0.7)
    ax1.plot(t_val, x_pred, 'r--', linewidth=2, label='Predicted x(t)', alpha=0.9)

    if t_meas is not None and x_meas_data is not None:
        ax1.scatter(t_meas, x_meas_data, s=30, c='g', marker='o',
                   label='Measurement data', alpha=0.6, edgecolors='k')

    ax1.set_xlabel('Time (t)', fontsize=11)
    ax1.set_ylabel('x(t)', fontsize=11)
    ax1.set_title(f'Van der Pol: x(t) vs Time{param_title_1}', fontsize=12)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=9)

    # 2. Time series plot for y(t)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(t_val, y_true, 'b-', linewidth=2, label='True y(t)', alpha=0.7)
    ax2.plot(t_val, y_pred, 'r--', linewidth=2, label='Predicted y(t)', alpha=0.9)

    if t_meas is not None and y_meas_data is not None:
        ax2.scatter(t_meas, y_meas_data, s=30, c='g', marker='o',
                   label='Measurement data', alpha=0.6, edgecolors='k')

    ax2.set_xlabel('Time (t)', fontsize=11)
    ax2.set_ylabel('y(t)', fontsize=11)
    ax2.set_title(f'Van der Pol: y(t) vs Time{param_title_2}', fontsize=12)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=9)

    # 3. Phase portrait (x vs y)
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(x_true, y_true, 'b-', linewidth=1.5, label='True trajectory', alpha=0.6)
    ax3.plot(x_pred, y_pred, 'r--', linewidth=1.5, label='Predicted trajectory', alpha=0.8)

    # Add starting point markers
    ax3.scatter(x_true[0], y_true[0], s=100, c='g', marker='o',
               label='Start (true)', edgecolors='k', zorder=5)
    ax3.scatter(x_pred[0], y_pred[0], s=100, c='orange', marker='s',
               label='Start (pred)', edgecolors='k', zorder=5)

    if x_meas_data is not None and y_meas_data is not None:
        ax3.scatter(x_meas_data, y_meas_data, s=40, c='purple', marker='^',
                   label='Measurements', alpha=0.6, edgecolors='k')

    ax3.set_xlabel('x', fontsize=11)
    ax3.set_ylabel('y', fontsize=11)
    ax3.set_title('Phase Portrait', fontsize=12)
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(fontsize=9)
    ax3.set_aspect('equal', adjustable='datalim')

    # 4. 3D plot (x, y, t)
    ax4 = fig.add_subplot(2, 2, 4, projection='3d')

    # Create colormap based on time
    colors = plt.cm.viridis((t_val - t_val.min()) / (t_val.max() - t_val.min()))

    # Plot true trajectory
    ax4.plot(x_true, y_true, t_val, 'b-', linewidth=1, alpha=0.6, label='True')

    # Plot predicted trajectory
    ax4.plot(x_pred, y_pred, t_val, 'r--', linewidth=1, alpha=0.8, label='Predicted')

    # Add scatter points for better visualization
    step = max(1, len(t_val) // 200)
    ax4.scatter(x_true[::step], y_true[::step], t_val[::step],
               c=colors[::step], s=10, alpha=0.5, label='True points')

    ax4.set_xlabel('x(t)', fontsize=10)
    ax4.set_ylabel('y(t)', fontsize=10)
    ax4.set_zlabel('Time (t)', fontsize=10)
    ax4.set_title('3D Trajectory', fontsize=12)

    # Adjust viewing angle
    ax4.view_init(elev=20, azim=45)
    ax4.legend(fontsize=9)

    # ----------------------------------------------------------
    # 5) Add error subplots if needed (optional)
    # ----------------------------------------------------------
    plt.tight_layout()

    # Save figures
    fig.savefig(path_prefix + "_vdp_full.png", dpi=300, bbox_inches='tight')
    fig.savefig(path_prefix + "_vdp_full.pdf", format='pdf',
               bbox_inches='tight', dpi=300, transparent=True)

    # Also create a separate figure for errors
    fig_err, axes_err = plt.subplots(2, 2, figsize=(12, 8))

    # Error calculations
    x_err = np.abs(x_pred - x_true)
    y_err = np.abs(y_pred - y_true)
    phase_err = np.sqrt((x_pred - x_true)**2 + (y_pred - y_true)**2)

    # Plot errors
    axes_err[0, 0].plot(t_val, x_err, 'r-', linewidth=1)
    axes_err[0, 0].set_xlabel('Time (t)')
    axes_err[0, 0].set_ylabel('|x_pred - x_true|')
    axes_err[0, 0].set_title('Absolute Error in x(t)')
    axes_err[0, 0].grid(True, alpha=0.3)

    axes_err[0, 1].plot(t_val, y_err, 'b-', linewidth=1)
    axes_err[0, 1].set_xlabel('Time (t)')
    axes_err[0, 1].set_ylabel('|y_pred - y_true|')
    axes_err[0, 1].set_title('Absolute Error in y(t)')
    axes_err[0, 1].grid(True, alpha=0.3)

    axes_err[1, 0].plot(t_val, phase_err, 'g-', linewidth=1)
    axes_err[1, 0].set_xlabel('Time (t)')
    axes_err[1, 0].set_ylabel('Phase Space Error')
    axes_err[1, 0].set_title('Phase Space Error (L2 norm)')
    axes_err[1, 0].grid(True, alpha=0.3)

    # Histogram of errors
    axes_err[1, 1].hist(phase_err, bins=50, alpha=0.7, color='purple', edgecolor='black')
    axes_err[1, 1].set_xlabel('Phase Space Error')
    axes_err[1, 1].set_ylabel('Frequency')
    axes_err[1, 1].set_title('Error Distribution')
    axes_err[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_err.savefig(path_prefix + "_vdp_errors.png", dpi=300, bbox_inches='tight')
    fig_err.savefig(path_prefix + "_vdp_errors.pdf", format='pdf',
                   bbox_inches='tight', dpi=300, transparent=True)

    plt.close(fig)
    plt.close(fig_err)
