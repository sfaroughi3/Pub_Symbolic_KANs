"""Model and selection machinery: shapes, determinism of the discrete selection, schedules."""

import math

import pytest
import torch

from symkan.models import (
    SymbolicKAN,
    freeze_edge_mask_from_conf,
    maybe_snap_logits_to_argmax,
    schedule_tau,
    selection_penalty,
    straight_through_top1,
    unit_gate_penalty,
)
from symkan.symbolic.audit import eval_symbolic_selected

LIB = ("sin", "cos", "x")


def _tiny_model(**kw):
    torch.manual_seed(0)
    defaults = dict(in_dim=2, hidden_units=3, edges_per_unit=2, num_blocks=2, lib=LIB,
                    tau_init=1.5, hard=False, residual=True, train_proj_b=True,
                    train_prim_beta=False, train_prim_bias=True, train_readout_bias=False,
                    use_unit_gates=False, output_dim=1)
    defaults.update(kw)
    return SymbolicKAN(**defaults)


def test_forward_shapes_and_alpha_count():
    model = _tiny_model(output_dim=2)
    x = torch.rand(5, 2)
    y, alphas, h, unit_gates = model(x)
    assert y.shape == (5, 2)
    assert h.shape == (5, 3)
    assert len(alphas) == 2 * 3 * 2            # blocks * units * edges
    assert all(a.shape == (len(LIB),) for a in alphas)
    assert unit_gates == []                    # use_unit_gates=False


def test_inverse_params_from_list():
    model = _tiny_model(use_inverse_params=True, num_inverse_params=2, inverse_init_list=[0.3, 0.7])
    assert [float(p.detach()) for p in model.inverse_params] == pytest.approx([0.3, 0.7])
    assert all(p.requires_grad for p in model.inverse_params)


def test_straight_through_top1_is_one_hot_forward():
    s = torch.tensor([0.2, 0.5, 0.3], requires_grad=True)
    out = straight_through_top1(s)
    assert torch.equal(out.detach(), torch.tensor([0.0, 1.0, 0.0]))
    out.sum().backward()
    assert torch.equal(s.grad, torch.ones(3))  # gradient passes straight through


def test_schedule_tau_endpoints():
    assert math.isclose(schedule_tau(0, 100, 4.0, 0.2), 4.0)
    assert math.isclose(schedule_tau(99, 100, 4.0, 0.2), 0.2)
    assert math.isclose(schedule_tau(0, 1, 4.0, 0.2), 4.0)


def test_selection_penalty_vanishes_for_one_hot():
    alphas = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])]
    assert float(selection_penalty(alphas, 0.9, 0.9)) < 1e-6
    assert float(selection_penalty([], 0.9, 0.9)) == 0.0
    uniform = [torch.full((3,), 1.0 / 3)]
    assert float(selection_penalty(uniform, 0.9, 0.9)) > 0.5


def test_unit_gate_penalty():
    assert float(unit_gate_penalty([], 1.0)) == 0.0
    assert float(unit_gate_penalty([torch.tensor(0.2), torch.tensor(0.4)], 2.0)) == pytest.approx(0.6)


def test_freeze_edge_mask_is_one_hot_per_unit():
    model = _tiny_model()
    freeze_edge_mask_from_conf(model)
    for block in model.blocks:
        assert block.edge_mask.shape == (3, 2)
        assert torch.equal(block.edge_mask.sum(dim=1), torch.ones(3))


def test_symbolic_evaluator_matches_hardened_network():
    """After hardening (edge mask frozen, gates snapped, hard mode) the faithful
    symbolic evaluator reproduces the network output."""
    model = _tiny_model()
    freeze_edge_mask_from_conf(model)
    maybe_snap_logits_to_argmax(model, snap_strength=8.0)
    for b in model.blocks:
        for phi in b.phi:
            phi.hard = True
    model.eval()
    x = torch.rand(20, 2)
    with torch.no_grad():
        y_net, _, _, _ = model(x)
        y_sym = eval_symbolic_selected(model, x)
    assert torch.allclose(y_net, y_sym, atol=1e-5)
