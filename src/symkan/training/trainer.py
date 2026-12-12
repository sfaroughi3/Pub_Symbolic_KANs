"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.training.trainer
Description: The Symbolic-KAN training procedure, shared by all problems:
  1. generate the dataset of the selected Problem,
  2. build the SymbolicKAN model,
  3. Adam phase with temperature annealing + selection penalties,
  4. harden/snap the discrete architecture,
  5. LBFGS fine-tuning with the frozen architecture.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``symKanTraining.py``, itself a merge of
the Laplace, Van der Pol and reaction-diffusion trainers, which differed
only in their argument lists).  The optimisation loop is unchanged; the
settings are now read from an ``ExperimentConfig`` (a plain dictionary in
the original format is also accepted) and ``run_dir`` may be a ``Path``.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Dict, Mapping, Tuple, Union

import numpy as np
import torch

from symkan.config import ExperimentConfig
from symkan.models.network import SymbolicKAN
from symkan.models.selection import (
    freeze_edge_mask_from_conf,
    maybe_snap_logits_to_argmax,
    report_architecture_for_lbfgs,
    schedule_tau,
    selection_penalty,
    snap_unit_gates_to_bool,
    snapshot_soft_gates,
    unit_gate_penalty,
)
from symkan.problems.base import Problem
from symkan.symbolic.audit import report_selected_primitives
from symkan.training.metrics import relative_error
from symkan.utils.device import get_device
from symkan.utils.logging import log_print
from symkan.visualization.architecture_plots import plot_alpha_grid_all_units_with_edge_conf

__all__ = ["train_symkan"]


# ==========================================================
# Training
# ==========================================================
def train_symkan(problem: Problem, cfg: Union[ExperimentConfig, Mapping], run_dir: Union[str, Path],
                 seed: int) -> Tuple[SymbolicKAN, float, Dict[str, torch.Tensor]]:
    """
    Train a Symbolic-KAN on `problem` with the settings in `cfg`
    (an ``ExperimentConfig`` from ``symkan.config``) and write all files
    into `run_dir`.

    Returns
    -------
    model    : the trained SymbolicKAN (state after LBFGS)
    rel_err  : last validation relative error
    data     : the dataset dictionary from problem.make_dataset()
    """
    if not isinstance(cfg, ExperimentConfig):
        cfg = ExperimentConfig.from_dict(cfg)
    run_dir = str(run_dir)
    DEVICE = get_device()

    data_cfg  = cfg.data
    model_cfg = cfg.model
    w         = cfg.loss_weights
    tr        = cfg.training
    adv       = cfg.advanced

    # ---- unpack settings (names kept from the original function) ----
    hidden_units   = model_cfg.hidden_units
    edges_per_unit = model_cfg.edges_per_unit
    num_blocks     = model_cfg.num_blocks
    lib            = tuple(model_cfg.lib)

    epochs         = tr.epochs
    adam_epochs    = tr.adam_epochs
    lbfgs_steps    = tr.lbfgs_steps
    lbfgs_max_iter = tr.lbfgs_max_iter
    lr             = tr.lr
    use_lbfgs      = tr.use_lbfgs
    print_every    = tr.print_every
    ckpt_every     = tr.ckpt_every

    tau_start, tau_end, drop_tau_to = adv.tau_start, adv.tau_end, adv.drop_tau_to
    sel_w_start, sel_w_end = adv.sel_w_start, adv.sel_w_end
    entropy_weight, nms_weight = adv.entropy_weight, adv.nms_weight
    sel_start_frac = adv.sel_start_frac
    unit_gate_w    = adv.unit_gate_w
    Middle_LBFGS_harden = adv.middle_lbfgs_harden
    do_logit_snap  = adv.do_logit_snap
    hard_gumbel    = adv.hard_gumbel
    residual       = adv.residual
    train_proj_b   = adv.train_proj_b
    train_prim_beta = adv.train_prim_beta
    train_prim_bias = adv.train_prim_bias
    train_readout_bias = adv.train_readout_bias
    use_unit_gates = adv.use_unit_gates
    freeze_edges_for_lbfgs = adv.freeze_edges_for_lbfgs
    w_pde, w_bc, w_data, w_ic = w.w_pde, w.w_bc, w.w_data, w.w_ic

    torch.manual_seed(seed); np.random.seed(seed)

    # ----------------------------------------------------------------------
    # Dataset (problem-specific; see genData.py)
    # ----------------------------------------------------------------------
    pde_data = problem.make_dataset(
        n_colloc=data_cfg.n_colloc,
        n_bc=data_cfg.n_bc,
        n_ic=data_cfg.n_ic,
        n_val=data_cfg.n_val,
        n_measu=data_cfg.n_measu,
        device=DEVICE,
    )
    Xval = pde_data["x_val"]
    Yval = pde_data["y_val"]

    # ----------------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------------
    num_inverse = problem.num_inverse_params
    model = SymbolicKAN(
        in_dim=problem.in_dim, hidden_units=hidden_units, edges_per_unit=edges_per_unit,
        num_blocks=num_blocks, tau_init=tau_start, hard=hard_gumbel,
        residual=residual, lib=lib,
        train_proj_b=train_proj_b,
        train_prim_beta=train_prim_beta,
        train_prim_bias=train_prim_bias,
        use_unit_gates=use_unit_gates,
        train_readout_bias=train_readout_bias,
        use_inverse_params=(num_inverse > 0),
        num_inverse_params=num_inverse,
        inverse_init_list=list(problem.inverse_init) if num_inverse > 0 else None,
        output_dim=problem.out_dim,
    ).to(DEVICE)

    # ----------------------------------------------------------
    # Separate gate parameters vs normal parameters
    # ----------------------------------------------------------
    gate_params = []
    normal_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".gates") or name.endswith(".unit_logit"):
            gate_params.append(p)     # edge primitive logits / unit kill logits
        else:
            normal_params.append(p)

    log_print(f"[Optimizer] normal_params={len(normal_params)}, gate_params={len(gate_params)}")

    opt = torch.optim.AdamW(
        [
            {"params": normal_params, "lr": lr},
            {"params": gate_params, "lr": lr * 0.2, "weight_decay": 1e-2, "betas": (0.0, 0.999)},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # ----------------------------------------------------------------------
    # Loss logging CSV
    # ----------------------------------------------------------------------
    loss_csv_path = os.path.join(run_dir, "loss_history.csv")
    loss_f = open(loss_csv_path, "w", newline="")
    loss_writer = csv.writer(loss_f)
    loss_writer.writerow([
        "phase", "index", "Global_Step", "Loss_Total", "Loss_MSE", "Loss_Edge_SELEC",
        "Loss_bias_REG", "Loss_Gate_REG", "Validation_MSE", "Loss_PDE", "Loss_BC", "Loss_IC",
        "Relative_Error",
    ])
    last_val_mse = float("nan")
    rel_err = float("nan")

    # ----------------------------------------------------------------------
    # Training loop (ADAM)
    # ----------------------------------------------------------------------
    best_val = float("inf")
    best_path = os.path.join(run_dir, "model_best.pt")
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tau = schedule_tau(epoch, epochs, tau_start, tau_end)
        model.set_temperature(max(tau, tau_end))
        opt.zero_grad()

        # ----- selection ramp -----
        start_ep = int(sel_start_frac * epochs)
        if epoch < start_ep:
            sel_w = 0.0
        else:
            t_sel = (epoch - start_ep) / max(1, epochs - start_ep)
            sel_w = sel_w_start + (sel_w_end - sel_w_start) * (t_sel ** 2)

        # ----- physics / data losses (problem-specific) -----
        mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates = problem.pde_losses(
            model, pde_data, DEVICE
        )
        loss_data = w_data * mse_data + w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic

        # ----- curvature boosting schedule (kept from the original; its weight is 0) -----
        curv_boost_end = int(0.5 * epochs)
        if epoch <= curv_boost_end:
            loss_data = loss_data - 0 * curv_loss

        # ----- selection penalty -----
        sel = sel_w * selection_penalty(alphas, entropy_weight, nms_weight)

        # ----- unit-gate regularization -----
        if unit_gate_w > 0.0:
            if epoch < start_ep:
                current_gate_w = 0.0
            else:
                t_gate = (epoch - start_ep) / max(1, epochs - start_ep)
                current_gate_w = unit_gate_w * t_gate
        else:
            current_gate_w = 0.0
        gate_reg = unit_gate_penalty(unit_gates, weight=current_gate_w)

        # ----- primitive bias regularization -----
        bias_reg = 0.0
        for b in model.blocks:
            for phi in b.phi:
                for pr in phi.prims:
                    bias_reg = bias_reg + (pr.bias_raw ** 2)
        bias_reg = 1e-4 * bias_reg

        total_loss_adam = loss_data + sel + bias_reg + gate_reg

        total_loss_adam.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); scheduler.step()

        # ---- print block ----
        if epoch % print_every == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                yv, alphas_v, _, unit_gates_v = model(Xval)
                val_mse = torch.mean((yv - Yval) ** 2).item()
                rel_err = relative_error(yv, Yval)
                A = torch.stack(alphas_v, dim=0) if len(alphas_v) > 0 else torch.ones(1, 1)
                sharp = A.max(dim=1).values.mean().item()
            last_val_mse = val_mse

            log_print(
                f"[Adam {epoch:4d}] tau={max(tau, tau_end):.2f} "
                f"loss={total_loss_adam.item():.3e} (mse={mse_data.item():.3e}, pde={loss_pde.item():.3e}, "
                f"bc={loss_bc.item():.3e}, ic={loss_ic.item():.3e}, "
                f"sel={sel.item():.3e}, uKill={gate_reg.item():.3e}, br={float(bias_reg):.3e}) "
                f"valMSE={val_mse:.3e} relErr={rel_err:.3e} sharp={sharp:.3f}"
                + _inverse_params_str(model, problem)
            )

            if val_mse < best_val:
                best_val = val_mse
                torch.save(model.state_dict(), best_path)

        # ---- log Adam epoch ----
        loss_writer.writerow([
            "adam", epoch, epoch,
            float(total_loss_adam.item()), float(mse_data.item()), float(sel.item()),
            float(bias_reg), float(gate_reg.item()), float(last_val_mse),
            float(loss_pde.item()), float(loss_bc.item()), float(loss_ic.item()), float(rel_err),
        ])

        # ---- checkpoints ----
        if ckpt_every > 0 and epoch % ckpt_every == 0:
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_adam_epoch{epoch}.pt"))

        # ---- break for LBFGS ----
        if use_lbfgs and epoch == adam_epochs:
            break

    global_step = epoch    # Adam epochs consumed these steps
    tau_last = max(tau, tau_end)
    log_print(f"ADAM done with tau={tau_last:.2f}.")

    # ----------------------------------------------------------------------
    # Early return (Adam only)
    # ----------------------------------------------------------------------
    if not use_lbfgs or adam_epochs >= epochs:
        log_print(f"Finished Adam-only in {time.time() - t0:.1f}s; best valMSE={best_val:.3e}")
        loss_f.close()
        return model, float(rel_err), pde_data

    # ----------------------------------------------------------------------
    # Harden gates + SNAP + LBFGS (timing controlled by Middle_LBFGS_harden)
    # ----------------------------------------------------------------------
    def _harden_and_snap_once(tag: str):
        """
        1) Snap edge gate logits and unit gate logits to discrete choices.
        2) Switch primitives to hard mode.
        3) Freeze ONLY the architecture parameters (gates + unit_logit).
        """
        # 0) Snapshot pre-snap logits for visualization and reporting
        snapshot_soft_gates(model)

        # 1) Plot the soft gate distribution (pre-snap state)
        plot_alpha_grid_all_units_with_edge_conf(model, run_dir, top_units=24)

        # 2) Report (uses the same soft logits as the plot)
        report_selected_primitives(model)

        # 3) Optionally freeze edge_mask from current confidences
        if freeze_edges_for_lbfgs:
            freeze_edge_mask_from_conf(model, unit_alive_threshold=0.5)
            log_print(f"{tag}: froze edge_mask from edge confidences (for LBFGS architecture).")
        else:
            for b in model.blocks:
                if hasattr(b, "edge_mask"):
                    b.edge_mask = None
            log_print(f"{tag}: no edge_mask frozen (edges inferred from gates).")

        # 4) Snap edges + unit gates (architecture selection)
        if do_logit_snap:
            maybe_snap_logits_to_argmax(model, snap_strength=8.0)
            log_print(f"{tag}: snapped edge logits to argmax.")
            snap_unit_gates_to_bool(model, threshold=0.5)
            log_print(f"{tag}: snapped unit gates.")

        # 5) Hard mode in forward (values already snapped above)
        for b in model.blocks:
            for phi in b.phi:
                phi.hard = True
        log_print(f"{tag}: hardened gates (phi.hard=True).")

        # 6) Freeze architecture so LBFGS cannot move it
        arch_param_count = 0
        for b in model.blocks:
            for phi in b.phi:
                if hasattr(phi, "gates") and phi.gates is not None:
                    phi.gates.requires_grad_(False)
                    arch_param_count += phi.gates.numel()
            if hasattr(b, "unit_logit") and b.unit_logit is not None:
                b.unit_logit.requires_grad_(False)
                arch_param_count += b.unit_logit.numel()

        report_selected_primitives(model)
        log_print(f"{tag}: froze {arch_param_count} architecture parameters (gates + unit_logit).")

    if not Middle_LBFGS_harden:
        # one-hot before LBFGS, tau fixed to drop_tau_to
        tau_now = drop_tau_to
        model.set_temperature(tau_now)
        _harden_and_snap_once("Before-LBFGS")
        log_print(f"Middle_LBFGS_harden=False: LBFGS with hard gates, tau={tau_now:.2f}.")
    else:
        # start from Adam tau, anneal smoothly, harden mid-LBFGS
        tau_now = tau_last
        model.set_temperature(tau_now)
        log_print(
            f"Middle_LBFGS_harden=True: start LBFGS soft with tau~{tau_now:.2f}, "
            f"will anneal toward drop_tau_to={drop_tau_to:.2f} and harden mid-way."
        )

    report_architecture_for_lbfgs(model)

    opt_lbfgs = torch.optim.LBFGS(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.3,
        max_iter=lbfgs_max_iter,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    # values computed inside the closure, reused for logging
    lbfgs_state = {"loss": None, "mse": None, "loss_pde": 0.0, "loss_bc": 0.0,
                   "loss_ic": 0.0, "sel": 0.0, "gate": 0.0}

    def lbfgs_step():
        def closure():
            opt_lbfgs.zero_grad(set_to_none=True)

            mse_, mse_data_, loss_pde_, loss_bc_, loss_ic_, curv_loss_, al_lbfgs, unit_gates_lbfgs = problem.pde_losses(
                model, pde_data, DEVICE
            )
            loss_data_ = w_data * mse_data_ + w_pde * loss_pde_ + w_bc * loss_bc_ + w_ic * loss_ic_

            # selection + unit-gate regularization (weight 0 in LBFGS, as in the original)
            sel_ = 0 * sel_w_end * selection_penalty(al_lbfgs, entropy_weight, nms_weight)
            gate_reg_ = 0 * unit_gate_penalty(unit_gates_lbfgs, weight=unit_gate_w)

            total_loss_lbgfs = loss_data_ + sel_ + gate_reg_

            if not torch.isfinite(total_loss_lbgfs):
                dummy = sum((p ** 2).sum() for p in model.parameters()) * 0.0
                return dummy + torch.tensor(1e6, device=DEVICE)

            lbfgs_state["loss"] = total_loss_lbgfs.detach().item()
            lbfgs_state["mse"] = mse_.detach().item()
            lbfgs_state["loss_pde"] = loss_pde_.detach().item()
            lbfgs_state["loss_bc"] = loss_bc_.detach().item()
            lbfgs_state["loss_ic"] = loss_ic_.detach().item()
            lbfgs_state["sel"] = sel_.detach().item()
            lbfgs_state["gate"] = gate_reg_.detach().item()

            total_loss_lbgfs.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return total_loss_lbgfs

        return opt_lbfgs.step(closure)

    # ----------------------------------------------------------------------
    # LBFGS loop
    # ----------------------------------------------------------------------
    hardened_mid = False
    mid_step = lbfgs_steps // 2 if lbfgs_steps > 1 else 1

    lbfgs_tol = 1e-8          # relative tolerance on loss change
    lbfgs_patience = 5        # consecutive "no-change" steps before stopping
    prev_lbfgs_loss = None
    noimprove_steps = 0
    val_mse = last_val_mse

    for step in range(1, lbfgs_steps + 1):
        global_step += 1

        # --- tau schedule for LBFGS ---
        if Middle_LBFGS_harden and not hardened_mid:
            t_frac = min(step / max(1, mid_step), 1.0)
            tau_now = tau_last + (drop_tau_to - tau_last) * t_frac
        model.set_temperature(tau_now)

        # Run one LBFGS step (closure fills lbfgs_state)
        loss_lbfgs = lbfgs_step()
        if isinstance(loss_lbfgs, torch.Tensor):
            loss_lbfgs = loss_lbfgs.item()

        # ------------- early stopping on LBFGS -------------
        if prev_lbfgs_loss is None or not math.isfinite(prev_lbfgs_loss):
            prev_lbfgs_loss = loss_lbfgs
            noimprove_steps = 0
        else:
            rel_change = abs(prev_lbfgs_loss - loss_lbfgs) / max(1.0, abs(prev_lbfgs_loss))
            if rel_change < lbfgs_tol:
                noimprove_steps += 1
            else:
                noimprove_steps = 0
                prev_lbfgs_loss = loss_lbfgs

        if noimprove_steps >= lbfgs_patience:
            log_print(
                f"LBFGS early stop at step {step}: "
                f"relative loss change < {lbfgs_tol:.1e} for {lbfgs_patience} consecutive steps "
                f"(loss ~ {loss_lbfgs:.3e})."
            )
            break

        # --- optional mid-LBFGS harden/snap ---
        if Middle_LBFGS_harden and (not hardened_mid) and step >= mid_step:
            _harden_and_snap_once(f"Middle-LBFGS (step {step}/{lbfgs_steps})")
            hardened_mid = True
            tau_now = drop_tau_to
            model.set_temperature(tau_now)

        # --- validation metrics ---
        with torch.no_grad():
            yv, al_v, _, unit_gates_v = model(Xval)
            val_mse = torch.mean((yv - Yval) ** 2).item()
            rel_err = relative_error(yv, Yval)
            A = torch.stack(al_v, dim=0) if len(al_v) > 0 else torch.ones(1, 1)
            sharp = A.max(dim=1).values.mean().item()

            if val_mse < best_val:
                best_val = val_mse
                torch.save(model.state_dict(), best_path)

        mse_tr = lbfgs_state["mse"]
        loss_pde_lbfgs = lbfgs_state["loss_pde"]
        loss_bc_lbfgs = lbfgs_state["loss_bc"]
        loss_ic_lbfgs = lbfgs_state["loss_ic"]
        sel_tr = lbfgs_state["sel"]
        gate_lbfgs = lbfgs_state["gate"]
        total_lbfgs = lbfgs_state["loss"]

        hard_flag = any(phi.hard for b in model.blocks for phi in b.phi)

        if step % 10 == 0 or step == 1:
            log_print(
                f"[LBFGS {step:3d}/{lbfgs_steps}] "
                f"tau={tau_now:.2f} hard={hard_flag} "
                f"loss={total_lbfgs:.3e} "
                f"train_mse={mse_tr:.3e} "
                f"pde={loss_pde_lbfgs:.3e} bc={loss_bc_lbfgs:.3e} ic={loss_ic_lbfgs:.3e} "
                f"sel={sel_tr:.3e} uKill={gate_lbfgs:.3e} "
                f"valMSE={val_mse:.3e} relErr={rel_err:.3e} sharp={sharp:.3f}"
                + _inverse_params_str(model, problem)
            )

        loss_writer.writerow([
            "lbfgs", step, global_step,
            float(total_lbfgs), float(mse_tr), float(sel_tr),
            float(0.0), float(gate_lbfgs), float(val_mse),
            float(loss_pde_lbfgs), float(loss_bc_lbfgs), float(loss_ic_lbfgs), float(rel_err),
        ])

    loss_f.close()
    log_print(f"Finished Adam+LBFGS in {time.time() - t0:.1f}s; last valMSE={val_mse:.3e} ; last relErr={rel_err:.3e}")

    return model, float(rel_err), pde_data



def _inverse_params_str(model, problem):
    """' | a=0.98, mu=0.012' for inverse problems, '' otherwise."""
    if problem.num_inverse_params == 0:
        return ""
    parts = [f"{n}={float(p.detach().cpu().item()):.4f}"
             for n, p in zip(problem.param_names, model.inverse_params)]
    return " | " + ", ".join(parts)
