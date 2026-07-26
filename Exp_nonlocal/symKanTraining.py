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

# symbolic_kan method
# -----------------------------------------------------------
# -----------------------------------------------------------

import os, math, time, json, csv
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import csv

# Import required utils to construct a symbolic KAN model

from symKanClass import *
from visUtil import *
from genDataUtil import *
from primitiveUtil import *


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


matplotlib.rcParams['text.usetex'] = False


# ==========================================================
# RE Metric Definition
# ==========================================================

def relative_error(y_pred, y_true):
    num = torch.norm(y_pred - y_true)
    den = torch.norm(y_true) + 1e-12
    return (num / den).item()


# ==========================================================
# Training
# ==========================================================
def train_regression_onehot(
    # data
    in_dim=1, RUN_DIR = None,
    n_train=456, n_val=512, x_range=(-5.0, 5.0), noise_std=0.0,
    # model
    hidden_units=20, edges_per_unit=3, num_blocks=2,
    lib=("id","x","x","x2","x3","sin","cos","exp","tanh"),
    tau_start=4.0, tau_end=0.2, drop_tau_to=0.1,  hard_gumbel=False, residual=True,
    # optimization
    epochs=2500, lr=5e-3, weight_decay=0.0,
    use_lbfgs=True, adam_epochs=1800, lbfgs_max_iter=15, lbfgs_steps=150,
    # selection
    sel_w_start=0.0, sel_w_end=5e-3, entropy_weight=0.2, nms_weight=0.1,
    sel_start_frac=0.6,
    unit_gate_w: float = 1e-4,
    # harden
    Middle_LBFGS_harden=True, do_logit_snap=True,
    # logging
    print_every=100, ckpt_every=400, seed=42,
    # NEW toggles
    train_proj_b: bool = True,
    train_prim_beta: bool = False,
    train_prim_bias: bool = False,
    train_readout_bias: bool = False,
    use_unit_gates: bool = True,
    freeze_edges_for_lbfgs: bool = True,
    # NEW: PDE vs regression
    if_pde_problem: bool = False,
    n_colloc_pde: int = 1000,
    n_bc_pde: int = 500,
    n_ic_pde: int = 0,
    n_measu_data: int = 0,
    w_pde: float = 1.0,
    w_bc: float = 1.0,
    w_data: float = 1.0,
    w_ic: float = 1.0,
    use_inverse_params=False,
    num_inverse_params=0,   # e.g., κ and f
    inverse_init=0.1,
):
  
    torch.manual_seed(seed); np.random.seed(seed)

    # ----------------------------------------------------------------------
    # Generate Dataset
    # ----------------------------------------------------------------------
    if not if_pde_problem:
        # standard regression (multi-dimensional)
        Xtr, Ytr, Xval, Yval, Xtr_raw, Xval_raw = make_dataset(
            in_dim=in_dim,
            n_train=n_train,
            n_val=n_val,
            x_range=x_range,
            noise_std=noise_std,
            device=DEVICE,
        )
        pde_data = None
        Xmeas_raw = Xtr
        Ymeas = Ytr
    else:
        # PDE: Laplace on [0,1]^in_dim with in_dim >= 2
        pde_data = make_pde_dataset(
            in_dim=in_dim,
            n_colloc=n_colloc_pde,
            n_bc=n_bc_pde,
            n_ic=n_ic_pde,
            n_measu_data = n_measu_data,
            n_val=n_val,
            device=DEVICE,
        )
        Xtr = None
        Ytr = None
        Xtr_raw = None
        Xval = pde_data["x_val"]
        Xval_raw = pde_data["x_val_raw"]
        Yval = pde_data["y_val"]
        Xmeas = pde_data["x_measu"]
        Xmeas_raw = pde_data["x_measu_raw"]
        Ymeas = pde_data["y_measu"]

                
    # ----------------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------------
    model = SymbolicKAN(
        in_dim=in_dim, hidden_units=hidden_units, edges_per_unit=edges_per_unit,
        num_blocks=num_blocks, tau_init=tau_start, hard=hard_gumbel,
        residual=residual, lib=lib,
        train_proj_b=train_proj_b,
        train_prim_beta=train_prim_beta,
        train_prim_bias=train_prim_bias,
        use_unit_gates=use_unit_gates,
        train_readout_bias=train_readout_bias,
        use_inverse_params=use_inverse_params,
        num_inverse_params=num_inverse_params,   # e.g., κ and f
        inverse_init=inverse_init,
    ).to(DEVICE)
    
    # ----------------------------------------------------------
    # Separate gate parameters vs normal parameters
    # ----------------------------------------------------------
    gate_params = []
    normal_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # ---- gate parameters ----
        if (
            name.endswith(".gates") or           # edge primitive logits
            name.endswith(".unit_logit")          # unit kill logits
        ):
            gate_params.append(p)
        else:
            normal_params.append(p)

    log_print(
        f"[Optimizer] normal_params={len(normal_params)}, gate_params={len(gate_params)}"
    )
    
    opt = torch.optim.AdamW(
        [
            {"params": normal_params, "lr": lr},
            {
                "params": gate_params,
                "lr": lr * 0.2,
                "weight_decay": 1e-2,
                "betas": (0.0, 0.999)
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    




    # ----------------------------------------------------------------------
    # Save config
    # ----------------------------------------------------------------------
    cfg = dict(
        task=("pde" if if_pde_problem else "analytic_regression"),
        in_dim=in_dim, x_range=x_range, noise_std=noise_std,
        hidden_units=hidden_units, edges_per_unit=edges_per_unit, num_blocks=num_blocks, lib=list(lib),
        tau_start=tau_start, tau_end=tau_end, epochs=epochs, lr=lr, weight_decay=weight_decay,
        use_lbfgs=use_lbfgs, adam_epochs=adam_epochs, lbfgs_max_iter=lbfgs_max_iter, lbfgs_steps=lbfgs_steps,
        sel_w_start=sel_w_start, sel_w_end=sel_w_end, entropy_weight=entropy_weight, nms_weight=nms_weight,
        sel_start_frac=sel_start_frac,
        Middle_LBFGS_harden=Middle_LBFGS_harden, drop_tau_to=drop_tau_to, do_logit_snap=do_logit_snap,
        device=str(DEVICE), seed=seed,
        if_pde_problem=if_pde_problem,
        n_colloc_pde=n_colloc_pde,
        n_bc_pde=n_bc_pde,
        n_ic_pde=n_ic_pde,
        w_pde=w_pde,
        w_bc=w_bc,
        w_data=w_data,
        w_ic=w_ic,
    )

    with open(os.path.join(RUN_DIR, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ----------------------------------------------------------------------
    # Create loss logging CSV
    # ----------------------------------------------------------------------
    loss_csv_path = os.path.join(RUN_DIR, "loss_history.csv")
    loss_f = open(loss_csv_path, "w", newline="")
    loss_writer = csv.writer(loss_f)
    loss_writer.writerow([
        "phase",
        "index",
        "Global_Step",
        "Loss_Total",
        "Loss_MSE",
        "Loss_Edge_SELEC",
        "Loss_bias_REG",
        "Loss_Gate_REG",
        "Validation_MSE",
        "Loss_PDE",
        "loss_memory",
        "Loss_IC",
        "Relative_Error",
    ])
    last_val_mse = float("nan")

    # ----------------------------------------------------------------------
    # Training loop (ADAM)
    # ----------------------------------------------------------------------
    best_val = float("inf")
    best_path = os.path.join(RUN_DIR, "model_best.pt")
    t0 = time.time()

    for epoch in range(1, epochs+1):
        model.train()
        tau = schedule_tau(epoch, epochs, tau_start, tau_end)
        model.set_temperature(max(tau, tau_end))
        opt.zero_grad() # opt.zero_grad(set_to_none=True)

        # ----- selection ramp -----
        start_ep = int(sel_start_frac * epochs)
        if epoch < start_ep:
            sel_w = 0.0
        else:
            t_sel = (epoch - start_ep) / max(1, epochs - start_ep)
            sel_w = sel_w_start + (sel_w_end - sel_w_start) * (t_sel**2)

        
        
        # ---- PDE auto-diff & loss calc ----
        mse, mse_data, loss_pde, loss_memory, loss_ic, curv_loss, alphas, unit_gates = do_pde_autodiff(
            model, pde_data, DEVICE
        )
        loss_data = w_data *mse_data + w_pde * loss_pde + w_bc * loss_memory + w_ic * loss_ic
        
        # ----- curvature boosting schedule (only ADAM, early epochs) -----
        curv_boost_end = int(0.5 * epochs)   # e.g., first 50% of Adam for boosting
        if epoch <= curv_boost_end:
            # linearly decaying boost from curv_lambda_0 → 0
            t = epoch / max(1, curv_boost_end)
            curv_lambda_0 = 1.0              # you can tune this
            curv_weight = curv_lambda_0 * (1.0 - t)
            # BOOST curvature: subtract a positive multiple of curvature loss
            loss_data = loss_data - 0 * curv_loss
        else:
            loss_data = loss_data
        

        # ----- Selection Ramping -----
        sel = sel_w * selection_penalty(alphas, entropy_weight, nms_weight)
        # gate regularization
        if unit_gate_w > 0.0:
            if epoch < start_ep:
                current_gate_w = 0.0
            else:
                t_gate = (epoch - start_ep) / max(1, epochs - start_ep)
                current_gate_w = unit_gate_w * t_gate
        else:
            current_gate_w = 0.0
        gate_reg = unit_gate_penalty(unit_gates, weight=current_gate_w)

        # primitive bias regularization
        bias_reg = 0.0
        for b in model.blocks:
            for phi in b.phi:
                for pr in phi.prims:
                    bias_reg = bias_reg + (pr.bias_raw**2)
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
                DYval = Yval[:, 1:2]
                val_mse = torch.mean((yv - DYval)**2).item()
                rel_err = relative_error(yv, DYval)   
                A = torch.stack(alphas_v, dim=0) if len(alphas_v) > 0 else torch.ones(1, 1)
                sharp = A.max(dim=1).values.mean().item()
            last_val_mse = val_mse

            if not if_pde_problem:
                log_print(
                    f"[Adam {epoch:4d}] tau={max(tau,tau_end):.2f} "
                    f"loss={total_loss_adam.item():.3e} (mse={mse_data.item():.3e}, sel={sel.item():.3e}, "
                    f"uKill={gate_reg.item():.3e}, br={bias_reg.item():.3e}) "
                    f"valMSE={val_mse:.3e} relErr={rel_err:.3e} sharp={sharp:.3f}"
                )
            else:
                log_print(
                    f"[Adam {epoch:4d}] tau={max(tau,tau_end):.2f} "
                    f"loss={total_loss_adam.item():.3e} (mse={mse_data.item():.3e}, pde={loss_pde.item():.3e}, "
                    f"bc={loss_memory.item():.3e}, ic={loss_ic.item():.3e}, "
                    f"sel={sel.item():.3e}, uKill={gate_reg.item():.3e}, br={bias_reg.item():.3e}) "
                    f"DDDDvalMSE={val_mse:.3e} DDDDrelErr={rel_err:.3e} sharp={sharp:.3f}"
                )

            if val_mse < best_val:
                best_val = val_mse
                torch.save(model.state_dict(), best_path)


        # ---- log Adam epoch ----
        loss_writer.writerow([
            "adam",
            epoch,
            epoch,
            float(total_loss_adam.item()),
            float(mse_data.item()),
            float(sel.item()),
            float(bias_reg.item()),
            float(gate_reg.item()),
            float(last_val_mse),
            float(loss_pde.item()),
            float(loss_memory.item()),
            float(loss_ic.item()),
            float(rel_err),
        ])


        # ---- checkpoints ----
        if epoch % ckpt_every == 0:
            torch.save(model.state_dict(), os.path.join(RUN_DIR, f"model_adam_epoch{epoch}.pt"))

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
        log_print(f"Finished Adam-only in {time.time()-t0:.1f}s; best valMSE={best_val:.3e}")
        loss_f.close()
        return model, (Xtr, Ytr, Xval, Yval, Xtr_raw, Xval_raw, Xmeas_raw, Ymeas)
    
    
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

        # 1) Plot (uses gates_soft or gates; now it sees the pre-snap state)
        plot_alpha_grid_all_units_with_edge_conf(model, RUN_DIR, top_units=24)

        # 2) Report (uses same soft logits as the plot)
        report_selected_primitives(model)
        
        # 3) Optionally freeze edge_mask from current confidences
        if freeze_edges_for_lbfgs:
            freeze_edge_mask_from_conf(model, unit_alive_threshold=0.5)
            log_print(f"{tag}: froze edge_mask from edge confidences (for LBFGS architecture).")
        else:
            # ensure no stale masks from previous runs
            for b in model.blocks:
                if hasattr(b, "edge_mask"):
                    b.edge_mask = None
            log_print(f"{tag}: no edge_mask frozen (edges inferred from gates).")
        
        # --- 4) Snap edges + unit gates (architecture selection) ---
        if do_logit_snap:
            maybe_snap_logits_to_argmax(model, snap_strength=8.0)
            log_print(f"{tag}: snapped edge logits to argmax.")
            snap_unit_gates_to_bool(model, threshold=0.5)
            log_print(f"{tag}: snapped unit gates.")

        # --- 5) Hard mode in forward (but values already snapped above) ---
        for b in model.blocks:
            for phi in b.phi:
                phi.hard = True
        log_print(f"{tag}: hardened gates (phi.hard=True).")

        # --- 6) Freeze architecture perm/edge/unit so LBFGS cannot move them ---
        arch_param_count = 0
        for b in model.blocks:
            # edge-level primitive selection logits
            for phi in b.phi:
                if hasattr(phi, "gates") and phi.gates is not None:
                    phi.gates.requires_grad_(False)
                    arch_param_count += phi.gates.numel()

            # unit kill logits
            if hasattr(b, "unit_logit") and b.unit_logit is not None:
                b.unit_logit.requires_grad_(False)
                arch_param_count += b.unit_logit.numel()

        report_selected_primitives(model)
        log_print(f"{tag}: froze {arch_param_count} architecture parameters (gates + unit_logit).")

    if not Middle_LBFGS_harden:
        # Old behavior: one-hot before LBFGS, τ fixed to drop_tau_to
        tau_now = drop_tau_to
        model.set_temperature(tau_now)
        _harden_and_snap_once("Before-LBFGS")
        log_print(f"Middle_LBFGS_harden=False: LBFGS with hard gates, tau={tau_now:.2f}.")
    else:
        # New behavior: start from Adam τ, anneal smoothly, harden mid-LBFGS
        tau_now = tau_last
        model.set_temperature(tau_now)
        log_print(
            f"Middle_LBFGS_harden=True: start LBFGS soft with tau≈{tau_now:.2f}, "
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

    # State dict to reuse values computed inside closure (no extra PDE autograd outside)
    lbfgs_state = {
        "loss": None,
        "mse": None,
        "loss_pde": 0.0,
        "loss_memory": 0.0,
        "loss_ic": 0.0,
        "sel": 0.0,
        "gate": 0.0,
    }

    def lbfgs_step():
        def closure():
            opt_lbfgs.zero_grad(set_to_none=True)

            if not if_pde_problem:
                # ----- regression mode -----
                yp, al_lbfgs, _, unit_gates_lbfgs = model(Xtr)
                mse_ = torch.mean((yp - Ytr) ** 2)
                loss_pde_ = torch.tensor(0.0, device=DEVICE)
                loss_memory_ = torch.tensor(0.0, device=DEVICE)
                loss_ic_ = torch.tensor(0.0, device=DEVICE)
                loss_data_ = mse_
            else:
                # ---- do PDE auto-diff and loss calc ----
                mse_, mse_data_, loss_pde_, loss_memory_, loss_ic_, curv_loss_, al_lbfgs, unit_gates_lbfgs = do_pde_autodiff(
                    model, pde_data, DEVICE
                )
                loss_data_ = w_data *mse_data_ + w_pde * loss_pde_ + w_bc * loss_memory_ + w_ic * loss_ic_

            # selection + unit-gate regularization
            sel_ = 0*sel_w_end * selection_penalty(al_lbfgs, entropy_weight, nms_weight)
            gate_reg_ = 0*unit_gate_penalty(unit_gates_lbfgs, weight=unit_gate_w)
           
            
            total_loss_lbgfs = loss_data_ + sel_ + gate_reg_

            if not torch.isfinite(total_loss_lbgfs):
                dummy = sum((p**2).sum() for p in model.parameters()) * 0.0
                return dummy + torch.tensor(1e6, device=DEVICE)

            # store scalars for logging outside closure (no second PDE grad there)
            lbfgs_state["loss"] = total_loss_lbgfs.detach().item()
            lbfgs_state["mse"] = mse_.detach().item()
            lbfgs_state["loss_pde"] = loss_pde_.detach().item()
            lbfgs_state["loss_memory"] = loss_memory_.detach().item()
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

    # Early-stopping state (must live outside the loop)
    lbfgs_tol = 1e-8          # relative tolerance on loss change
    lbfgs_patience = 5        # how many consecutive "no-change" steps
    prev_lbfgs_loss = None
    noimprove_steps = 0

    for step in range(1, lbfgs_steps + 1):
        global_step += 1

        # --- τ schedule for LBFGS ---
        if Middle_LBFGS_harden and not hardened_mid:
            # Smoothly anneal τ from tau_last -> drop_tau_to over first half
            t_frac = min(step / max(1, mid_step), 1.0)
            tau_now = tau_last + (drop_tau_to - tau_last) * t_frac
        # if not Middle_LBFGS_harden, tau_now stays = drop_tau_to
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
            # relative change in loss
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
                f"(loss ≈ {loss_lbfgs:.3e})."
            )
            break
        # ---------------------------------------------------

        # --- optional mid-LBFGS harden/snap ---
        if Middle_LBFGS_harden and (not hardened_mid) and step >= mid_step:
            _harden_and_snap_once(f"Middle-LBFGS (step {step}/{lbfgs_steps})")
            hardened_mid = True
            # After hardening, just keep τ at drop_tau_to
            tau_now = drop_tau_to
            model.set_temperature(tau_now)

        # --------------------------------------------------------------
        # Evaluation for LBFGS logging (regression + PDE)
        # --------------------------------------------------------------
        
        # 1) Validation metrics (no grad needed)
        with torch.no_grad():
            yv, al_v, _, unit_gates_v = model(Xval)
            DYval = Yval[:, 1:2]
            val_mse = torch.mean((yv - DYval) ** 2).item()
            rel_err = relative_error(yv, DYval)   
            uKill_ = unit_gate_penalty(unit_gates_v, weight=unit_gate_w)
            A = torch.stack(al_v, dim=0) if len(al_v) > 0 else torch.ones(1, 1)
            sharp = A.max(dim=1).values.mean().item()
            
            # --- Update best model during LBFGS ---
            if val_mse < best_val:
                best_val = val_mse
                torch.save(model.state_dict(), best_path)

        # 2) Training metrics from lbfgs_state (no extra PDE autograd)
        mse_tr = lbfgs_state["mse"]
        loss_pde_lbfgs = lbfgs_state["loss_pde"]
        loss_memory_lbfgs = lbfgs_state["loss_memory"]
        loss_ic_lbfgs = lbfgs_state["loss_ic"]
        sel_tr = lbfgs_state["sel"]
        gate_lbfgs = lbfgs_state["gate"]
        total_lbfgs = lbfgs_state["loss"]

        current_tau = tau_now
        hard_flag = any(phi.hard for b in model.blocks for phi in b.phi)

        if step % 10 == 0 or step == 1:
            if not if_pde_problem:
                log_print(
                    f"[LBFGS {step:3d}/{lbfgs_steps}] "
                    f"tau={current_tau:.2f} hard={hard_flag} "
                    f"loss={total_lbfgs:.3e}"
                    f"train_mse={mse_tr:.3e} sel={sel_tr:.3e} uKill={gate_lbfgs:.3e} "
                    f"valMSE={val_mse:.3e} relErr={rel_err:.3e} sharp={sharp:.3f}"
                )
            else:
                log_print(
                    f"[LBFGS {step:3d}/{lbfgs_steps}] "
                    f"tau={current_tau:.2f} hard={hard_flag} "
                    f"loss={total_lbfgs:.3e}"
                    f"train_mse={mse_tr:.3e} "
                    f"pde={loss_pde_lbfgs:.3e} bc={loss_memory_lbfgs:.3e} ic={loss_ic_lbfgs:.3e} "
                    f"sel={sel_tr:.3e} uKill={gate_lbfgs:.3e} "
                    f"DDDDvalMSE={val_mse:.3e} DDDDrelErr={rel_err:.3e} sharp={sharp:.3f}"
                )

        # 3) CSV row consistent with header (lbfgs)
        if not if_pde_problem:
            lp = 0.0
            lb = 0.0
            li = 0.0
        else:
            lp = loss_pde_lbfgs
            lb = loss_memory_lbfgs
            li = loss_ic_lbfgs

        loss_writer.writerow([
            "lbfgs",
            step,
            global_step,
            float(total_lbfgs),
            float(mse_tr),
            float(sel_tr),
            float(0.0),              # bias_reg_lbfgs placeholder
            float(gate_lbfgs),
            float(val_mse),
            float(lp),
            float(lb),
            float(li),
            float(rel_err),
        ])
    
    #VS = 1.0
    
    Xval_ = Xval.clone().detach().requires_grad_(True)
    yv, al_v, _, unit_gates_v = model(Xval_)
    dHdx = torch.autograd.grad(
        yv,
        Xval_,
        grad_outputs=torch.ones_like(yv),
        create_graph=False,
        retain_graph=False
    )[0]

    u_pred = yv + dHdx #/ VS
    Du_pred = yv
    
    Uval = Yval[:, 0:1]
    DYval = Yval[:, 1:2]
    
    Dval_mse = torch.mean((Du_pred - DYval) ** 2).item()
    Drel_err = relative_error(Du_pred, DYval)   
    
    val_mse = torch.mean((u_pred - Uval) ** 2).item()
    rel_err = relative_error(u_pred, Uval)   
    
    loss_f.close()
    log_print(f"Finished Adam+LBFGS in {time.time()-t0:.1f}s; best valMSE={val_mse:.3e} ; best relErr ={rel_err:.3e} ; DDDbest valMSE={Dval_mse:.3e} ; DDDDbest relErr ={Drel_err:.3e}")
  
    
    return model, (rel_err, Drel_err), (Xtr, Ytr, Xval, Yval, Xtr_raw, Xval_raw, Xmeas_raw, Ymeas)

