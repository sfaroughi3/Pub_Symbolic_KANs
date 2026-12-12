"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.visualization.network_graph
Description: ``KANVisualizer`` draws the trained network as a layered graph
(inputs -> blocks -> outputs) with node size proportional to unit
importance, edge width proportional to connection magnitude, and each unit
annotated with its selected primitive and Alive/Killed status.

The drawing logic is taken from the original ``visUtil.py``.  Changes:
``draw`` accepts an optional ``input_names`` argument (the original
fallback labels are used when it is not given), and the "saved to" message
goes through the run logger.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

from typing import Optional, Sequence

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from symkan.utils.logging import log_print
from symkan.visualization.style import plt

__all__ = ["KANVisualizer"]


# =============================
# KART network visualizer (edge_mask + unit gates aware, multi-output)
# =============================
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

    def __init__(self, gate_blend=0.0, min_edge=1e-8, output_dim=None):
        """
        gate_blend in [0,1]: blend structural weight with edge gate confidence.
          0.0 -> widths purely from structural weight magnitudes
          1.0 -> multiply by max softmax(gates) inside unit
        """
        self.gate_blend = float(gate_blend)
        self.min_edge = float(min_edge)
        ##---------------------------------------------------Farinaz
        self.output_dim = output_dim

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

    ##---------------------------------------------------Farinaz
    def _compute_unit_importance(self, model):

        """
        Back-propagate readout magnitudes through each block's post weight (|.|).
        Returns list length L, each [H] (importance per unit per block).

        Supports multi-output models (output_dim > 1).
        """
        L = len(model.blocks)

        # Get readout weight - shape is [output_dim, hidden_units]
        Wout = self._to_np(getattr(model.readout, 'weight'))

        # For multi-output, we can take L2 norm across output dimensions
        # or sum of absolute values
        if Wout.ndim == 2:
            # Multi-output case: [output_dim, H_last]
            # Option 1: Take mean across outputs
            imp = np.abs(Wout).mean(axis=0)  # [H_last]
            # Option 2: Take max across outputs
            # imp = np.abs(Wout).max(axis=0)  # [H_last]
        else:
            # Single output case: already 1D
            imp = np.abs(Wout).reshape(-1)

        imps = [None] * L
        imps[-1] = imp.copy()

        # propagate importance backward through post layers
        for li in range(L - 2, -1, -1):
            post = model.blocks[li + 1].post

            # Check if post is a linear layer
            if isinstance(post, nn.Linear) and hasattr(post, 'weight') and post.weight is not None:
                W = self._to_np(post.weight)  # [H, H]
            elif hasattr(post, 'weight') and post.weight is not None:
                # Other type of layer with weights
                W = self._to_np(post.weight)
                # Ensure proper shape
                if W.ndim == 2 and W.shape[0] == W.shape[1]:
                    # Square weight matrix
                    pass
                else:
                    # Non-square or different shape - use identity
                    H = model.blocks[li + 1].hidden_units
                    W = np.eye(H, dtype=float)
            else:
                # Identity post (KART-style): use I
                H = model.blocks[li + 1].hidden_units
                W = np.eye(H, dtype=float)

            # include residual if present
            if getattr(model.blocks[li + 1], 'residual', False):
                H = W.shape[0]
                W = W + np.eye(H, dtype=W.dtype)

            # Check dimension compatibility
            if imp.shape[0] != W.shape[1]:
                log_print(f"Warning: Dimension mismatch at block {li+1}")
                log_print(f"  imp shape: {imp.shape}, W shape: {W.shape}")
                # Reshape imp if necessary
                if imp.shape[0] < W.shape[1]:
                    # Pad with zeros
                    new_imp = np.zeros(W.shape[1])
                    new_imp[:imp.shape[0]] = imp
                    imp = new_imp
                else:
                    # Truncate
                    imp = imp[:W.shape[1]]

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
    def draw(self, model, out_path="KAN_architecture.png", title=None,
             input_names: Optional[Sequence[str]] = None):
        """
        Draw the network of ``model`` and save it to ``out_path``.

        ``input_names`` (optional) labels the input nodes, e.g. the
        problem's ``input_names``; when it is omitted or has the wrong
        length the original fallback labels x, y, z, t, ... are used.
        """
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

        # Input nodes (the problem's names if given, else the original fallback)
        if input_names is not None and len(input_names) == in_dim:
            input_names = list(input_names)
        else:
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



        # --------- Edges: block -> block --------- Farinaz
        for li in range(1, L):
            blk = model.blocks[li]                 # target block
            prev_blk = model.blocks[li - 1]        # source block
            prev_H = prev_blk.hidden_units

            # Check if the source block has this unit
            if prev_H <= 0:
                continue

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

                # Check dimension
                if wvec.shape[0] != prev_H:
                    # If dimension mismatch, truncate or pad
                    if wvec.shape[0] > prev_H:
                        wvec = wvec[:prev_H]
                    else:
                        # Pad with zeros
                        new_wvec = np.zeros(prev_H)
                        new_wvec[:wvec.shape[0]] = wvec
                        wvec = new_wvec

                for j in range(prev_H):           # source unit in block li-1
                    # Check if source unit exists in graph
                    source_node = f"h{li}_{j+1}"
                    target_node = f"h{li+1}_{q+1}"

                    if source_node in G and target_node in G:
                        w = float(wvec[j]) * gate_conf_weight * float(imp_blocks[li][q]) * float(gate_prob)
                        if w > self.min_edge:
                            G.add_edge(
                                source_node,
                                target_node,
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
        ##---------------------------------------------------Farinaz
        # Get output dimension
        output_dim = model.readout.weight.shape[0]

        # Create output nodes based on output_dim
        for out_idx in range(output_dim):
            out_name = f"out{out_idx+1}" if output_dim > 1 else "out"
            G.add_node(out_name)

            # Position outputs vertically centered
            if output_dim > 1:
                y_pos = (out_idx - (output_dim-1)/2) * ygap * 1.5
            else:
                y_pos = 0.0

            pos[out_name] = ((L + 1) * xgap, y_pos)

            # Label output nodes
            if output_dim == 1:
                labels[out_name] = f"f({','.join(input_names[:in_dim])})"
            else:
                labels[out_name] = f"f{out_idx+1}({','.join(input_names[:in_dim])})"

            sizes[out_name] = 1600
            colors[out_name] = "#ffe0b2"

        # Connect each output to last hidden layer
        Wout = np.abs(self._to_np(model.readout.weight))  # [output_dim, H_last]

        for out_idx in range(output_dim):
            out_name = f"out{out_idx+1}" if output_dim > 1 else "out"
            for j, w_raw in enumerate(Wout[out_idx]):  # Iterate over hidden units
                gate_prob = unit_probs_last[j] if unit_probs_last is not None else 1.0
                w = float(w_raw) * float(gate_prob)
                if w > self.min_edge:
                    G.add_edge(f"h{L}_{j+1}", out_name, width=w, color="#4444aa")
        ##---------------------------------------------------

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
        log_print(f"[KANVisualizer] Saved architecture to: {out_path}")
