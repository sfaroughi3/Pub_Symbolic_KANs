"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.symbolic.audit
Description: Symbolic audit of a trained network: textual report of the
selected edge/primitive of every unit, a faithful symbolic evaluator that
re-computes the network output from the selected primitives only, and the
post-training comparison of that reconstruction with the neural model.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``visUtil.py``).

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import numpy as np
import torch

from symkan.primitives import PrimitiveLibrary
from symkan.utils.logging import log_print

__all__ = ["report_selected_primitives", "eval_symbolic_selected", "post_training_analysis"]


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

def post_training_analysis(model, Xval, Yval, run_dir, input_names=None):
    """
    Log the selected edge/primitive of every unit with its parameters,
    then compare the faithful symbolic reconstruction with the network
    (and with the validation data) in MSE / MAE / R^2.
    """
    log_print("\n=== Post-Training Symbolic Audit ===")

    # ---------------------------------------
    # Edge primitives per unit + unit status
    # ---------------------------------------
    log_print("\n[Symbolic Audit] Edge primitives per unit (mark selected, with unit kill status):")

    # Input names for pretty-printing
    try:
        in_dim = model.blocks[0].proj_w.shape[2]
    except Exception:
        in_dim = 1

    if input_names is not None and len(input_names) == in_dim:
        input_names = list(input_names)
    else:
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

