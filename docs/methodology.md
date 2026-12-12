# Methodology ↔ implementation

This document maps the Symbolic-KAN methodology to the code.  The
scientific logic is the original research implementation; the refactoring
only moved it into modules.  Formulas are written as they are computed.

## 1. Network (`symkan/models/network.py`)

**Primitive on an edge** (`SymbolicPrimitive`): for a scalar pre-activation `s`

    gamma = 3 tanh(gamma_raw),  amp = 3 tanh(amp_raw),
    beta  = tanh(beta_raw),     bias = tanh(bias_raw)        (beta, bias frozen at 0 unless trainable)
    y = amp * phi_kind(gamma * s + beta) + bias

`phi_kind` is evaluated by `PrimitiveLibrary.apply` (`symkan/primitives.py`;
some primitives clamp their argument, e.g. `exp` on [-6, 6], `sinh/cosh` on
[-4, 4]).

**Gated edge** (`GatedLibraryKAN1D`): gate logits `g ∈ R^M` (M = library size),

    alpha = gumbel_softmax(g, tau, hard),      y_edge = Σ_k alpha_k * y_k(s)

**Unit** (`SymbolicKANBlock`): unit `j` has `E = edges_per_unit` edges with
pre-activations `s_e = x · W[j,e,:] + b[j,e]`.  The edge confidence is
`conf_e = max softmax(g_e)`; the unit output is `h_j = Σ_e mask_e * y_e` where
`mask = straight_through_top1(softmax(conf))` during Adam (dynamic, with
gradient through the soft scores) and the frozen `edge_mask[j]` during LBFGS.
Optional unit gates `sigmoid(unit_logit[j])` (off in all paper experiments)
can kill a unit.  `post` is the identity (KART-style); with `residual=True`
the block output is `h_in + h` whenever the shapes agree.

**Network** (`SymbolicKAN`): `num_blocks` blocks, first block input
`in_dim`, then `hidden_units`; linear readout `W_out ∈ R^{out_dim × H}`
(bias optional).  Inverse problems add `nn.ParameterList` scalars
`inverse_params` initialised from `problem.inverse_init`.

## 2. Physics-informed losses (`symkan/problems/`)

Each `Problem.pde_losses(model, data, device)` returns
`(mse, mse_data, loss_pde, loss_bc, loss_ic, curv_loss, alphas, unit_gates)`.
Derivatives are obtained with autograd (`grad`).

| Problem | Residual on collocation points | Other terms |
|---|---|---|
| `LaplaceProblem` | `r = -Σ_k u_{x_k x_k} - f(x)` | boundary MSE against noisy Dirichlet values (`y_bc_noise`); no data term |
| `VanDerPolProblem` | `r1 = x' - a y`, `r2 = y' - (mu (1 - sign(x)|x|^b) y - c x)`; `a, mu, c = model.inverse_params` | initial-condition MSE at t=0 (weight `w_ic`, 0 in the original), measurement MSE |
| `ReactionDiffusionProblem` | `r = D u_xx + kappa tanh(u) - f(x)`; `kappa = model.inverse_params[0]` | boundary MSE at ±L, measurement MSE |

`f` is always evaluated explicitly (`data["f_colloc"]`); it is never assumed
to be zero.  `curv_loss` is a placeholder kept from the original code and
enters the training loss with weight 0.

The weighted loss is `w_data*mse_data + w_pde*loss_pde + w_bc*loss_bc + w_ic*loss_ic`.

## 3. Training (`symkan/training/trainer.py`)

1. **Seeding**: `torch.manual_seed(seed); np.random.seed(seed)`, then the
   dataset and the model are built (in that order).
2. **Optimiser**: AdamW with two groups – normal parameters at `lr`, gate
   parameters (`*.gates`, `*.unit_logit`) at `0.2 lr`, weight decay 1e-2,
   betas (0, 0.999) – and `CosineAnnealingLR(T_max=epochs)`.
3. **Adam phase** (epochs 1 … `adam_epochs`):
   - temperature `tau(epoch) = tau_end + ½ (tau_start - tau_end)(1 + cos(π epoch/(epochs-1)))`,
     clipped below at `tau_end` (`schedule_tau`);
   - selection weight 0 until `sel_start_frac * epochs`, then
     `sel_w = sel_w_start + (sel_w_end - sel_w_start) t²` with `t` the fraction of the remaining epochs;
   - `selection_penalty = (1 - mean max α) + entropy_weight·H(α) + nms_weight·(off-winner mass)`
     averaged over all edges;
   - unit-gate penalty (ramped, zero when gates are off) and primitive-bias
     regularisation `1e-4 Σ bias_raw²`;
   - gradient clipping at norm 5; validation MSE / relative error every
     `print_every` epochs; `model_best.pt` on the best validation MSE.
4. **Hardening** (`_harden_and_snap_once`, before LBFGS when
   `middle_lbfgs_harden=False`): snapshot soft gates (for plots/audit), plot
   the α grid, report selected primitives, freeze `edge_mask` from the edge
   confidences, snap gate logits to ±8 (`maybe_snap_logits_to_argmax`), snap
   unit gates, set `hard=True`, freeze gates and unit logits
   (`requires_grad=False`); temperature set to `drop_tau_to`.
5. **LBFGS phase**: `torch.optim.LBFGS(lr=0.3, max_iter=lbfgs_max_iter,
   history_size=50, strong_wolfe)` on the remaining trainable parameters,
   the same weighted physics loss (selection and gate penalties multiplied by
   0), gradient clipping at norm 1, early stopping when the relative loss
   change is below 1e-8 for 5 consecutive steps.

`loss_history.csv` records both phases against a global step counter.

## 4. Symbolic export and audit (`symkan/symbolic/`)

- `eval_symbolic_selected` re-evaluates the network using, per unit, the
  edge from `edge_mask` (or the most confident edge), the arg-max primitive
  of that edge with its `(gamma, beta, amp, bias)`, the same residual rule and
  the readout.  After hardening it matches `model(X)` (checked in
  `tests/test_model.py`).
- `post_training_analysis` logs the selected edge/primitive and parameters of
  every unit and the MSE/MAE/R² of the network and of the symbolic
  reconstruction against the validation data and against each other.
- `export_symbolic_equation_KART` composes the units block by block into
  closed-form expressions in terms of the original inputs; output `k` is
  `Σ_j W_out[k,j] h_j (+ bias_k)`, killed units are written as 0.  It calls
  `freeze_gates_argmax`, which snaps the gate logits in place.

## 5. Visualisation (`symkan/visualization/`)

Loss history (all non-zero `Loss_*` columns except `Loss_MSE` and
`Loss_bias_REG`), problem-specific solution plots (2D heat maps, 1D curve +
error, Van der Pol 4-panel + error figure, with `.npy` exports), α-grid per
unit/edge, per-unit gate bars, and the layered network graph
(`KANVisualizer`, node size ∝ readout-propagated importance, edge width ∝
projection weights).
