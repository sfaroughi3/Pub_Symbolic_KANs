"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.symbolic.export
Description: Composition of the trained network into closed-form
expressions (LaTeX and plain text), one per output, written to
``equation.tex`` / ``equation.txt``.

Note: ``export_symbolic_equation_KART`` calls ``freeze_gates_argmax``,
which snaps the gate logits of the model IN PLACE (as in the original
code), so call it after saving any checkpoint you want to keep soft.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``visUtil.py``).

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import os

import numpy as np
import torch

from symkan.primitives import PrimitiveLibrary
from symkan.utils.logging import log_print

__all__ = ["export_symbolic_equation_KART", "save_symbolic_equation", "freeze_gates_argmax"]


# ==========================================================
# Symbolic export (LaTeX + plain text)
# ==========================================================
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


def export_symbolic_equation_KART(model, input_names=("x",), output_names=("u",)):
    """
    Compose the trained network into closed-form expressions, one per output.

    Returns a dict with:
      - 'compositional_tex' : LaTeX, one line per output (joined by newlines)
      - 'compositional_txt' : the same in plain text
      - 'expanded_tex' / 'expanded_txt' : identical to the compositional forms

    Each output k is the readout  u_k = sum_j W[k,j] * h^{(L)}_j (+ bias_k),
    where h^{(L)}_j are the last-layer units written in terms of the
    original inputs.  Killed units (gate_prob <= 0.5) are treated as 0.

    Note: the original export summed the last-layer units with unit
    weights and ignored the trainable readout weights W; including W makes
    the exported formula agree with eval_symbolic_selected() and with the
    network output.
    """
    freeze_gates_argmax(model)

    in_dim = model.blocks[0].proj_w.shape[2]
    input_names = tuple(input_names)
    if len(input_names) != in_dim:
        input_names = tuple("xyzt"[:in_dim]) if in_dim <= 4 else tuple(f"x{i+1}" for i in range(in_dim))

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

    # readout: u_k = sum_j W[k,j] * h_j (+ bias_k)
    W = model.readout.weight.detach().cpu().numpy()            # [out_dim, H]
    b_param = getattr(model.readout, "bias", None)
    b_vec = b_param.detach().cpu().numpy().reshape(-1) if b_param is not None else np.zeros(W.shape[0])
    arg_str = ",".join(input_names)
    output_names = tuple(output_names)
    if len(output_names) != W.shape[0]:
        output_names = tuple(f"u{k+1}" for k in range(W.shape[0]))

    lines_tex, lines_txt = [], []
    for k in range(W.shape[0]):
        terms_tex, terms_txt = [], []
        for j, (expr_tex, expr_txt) in enumerate(zip(prev_exprs_tex, prev_exprs_txt)):
            w_kj = float(W[k, j])
            if abs(w_kj) < 1e-12 or expr_tex == "0":
                continue
            terms_tex.append(f"{_plus(w_kj)}\\,\\left[{expr_tex}\\right]")
            terms_txt.append(f"{_plus(w_kj)}*[{expr_txt}]")
        b_k = float(b_vec[k])
        if abs(b_k) > 1e-12 or not terms_tex:
            terms_tex.append(_plus(b_k))
            terms_txt.append(_plus(b_k))
        y_tex = " ".join(terms_tex)
        y_txt = " ".join(terms_txt)
        lines_tex.append(f"\\boxed{{\\;\\hat{{{output_names[k]}}}({arg_str}) = {y_tex}\\;}}")
        lines_txt.append(f"{output_names[k]}({arg_str}) = {y_txt}")

    compositional_tex = "\n".join(lines_tex)
    compositional_txt = "\n".join(lines_txt)
    expanded_tex = compositional_tex
    expanded_txt = compositional_txt

    return {
        "compositional_tex": compositional_tex,
        "compositional_txt": compositional_txt,
        "expanded_tex": expanded_tex,
        "expanded_txt": expanded_txt,
    }



def _fnum(v, tol=1e-12):
    if abs(v) < tol: return "0"
    return f"{v:.6g}"


def _plus(v):
    return ("+" if v >= 0 else "") + _fnum(v)


def save_symbolic_equation(model, run_dir, input_names=("x",), output_names=("u",)):
    """Write equation.tex / equation.txt into run_dir and append the formula to train.log."""
    sym = export_symbolic_equation_KART(model, input_names=input_names, output_names=output_names)
    tex_path = os.path.join(run_dir, "equation.tex")
    txt_path = os.path.join(run_dir, "equation.txt")
    with open(tex_path, "w") as f:
        f.write(sym["compositional_tex"] + "\n")
    with open(txt_path, "w") as f:
        f.write(sym["compositional_txt"] + "\n")

    log_print("\n=== Symbolic equation (readout-weighted sum of last-layer units) ===")
    log_print(sym["compositional_txt"])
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
