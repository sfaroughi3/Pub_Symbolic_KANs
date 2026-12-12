"""Problem definitions: datasets, reference solutions and residual losses on tiny sizes."""

import math

import pytest
import torch

from symkan.models import SymbolicKAN
from symkan.problems import (
    LAPLACE_CASES,
    LaplaceProblem,
    Problem,
    ReactionDiffusionProblem,
    VanDerPolProblem,
    get_problem,
    register_problem,
)
from symkan.problems.registry import PROBLEM_REGISTRY

DEVICE = torch.device("cpu")


def _model(problem, **kw):
    torch.manual_seed(0)
    n = problem.num_inverse_params
    return SymbolicKAN(in_dim=problem.in_dim, hidden_units=3, edges_per_unit=2, num_blocks=2,
                       lib=("sin", "cos", "x"), use_unit_gates=False, output_dim=problem.out_dim,
                       use_inverse_params=n > 0, num_inverse_params=n,
                       inverse_init_list=list(problem.inverse_init) if n else None, **kw)


def test_laplace_cases_are_consistent():
    """f must equal -Laplacian(u) for every registered case (checked by autograd)."""
    for name, (u_fn, f_fn) in LAPLACE_CASES.items():
        x = torch.rand(50, 2, dtype=torch.float64, requires_grad=True)
        u = u_fn(x[:, 0:1], x[:, 1:2])
        g = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        lap = sum(torch.autograd.grad(g[:, k:k + 1], x, torch.ones_like(u), create_graph=True)[0][:, k:k + 1]
                  for k in range(2))
        assert torch.allclose(-lap, f_fn(x[:, 0:1], x[:, 1:2]), atol=1e-6), name


def test_laplace_dataset_and_losses():
    p = LaplaceProblem(in_dim=2, case="poisson_sin_sin", bc_noise_std=0.0)
    data = p.make_dataset(n_colloc=40, n_bc=8, n_ic=0, n_val=10, n_measu=0, device=DEVICE)
    assert data["x_colloc"].shape == (40, 2) and data["f_colloc"].shape == (40, 1)
    assert data["x_bc"].shape == (8, 2)                     # 4 sides * (8 // 4)
    assert torch.equal(data["y_bc"], data["y_bc_noise"])    # no noise requested
    assert data["x_ic"].shape == (0, 2)
    out = p.pde_losses(_model(p), data, DEVICE)
    assert len(out) == 8
    assert all(torch.isfinite(t) for t in out[:6])
    assert float(out[0]) == 0.0 and float(out[4]) == 0.0    # no data term, no IC


def test_laplace_rejects_bad_settings():
    with pytest.raises(ValueError):
        LaplaceProblem(in_dim=1)
    with pytest.raises(ValueError):
        LaplaceProblem(case="no_such_case")


def test_reaction_diffusion_source_term_is_consistent():
    """f = D u'' + kappa tanh(u) with u = sin^3(omega x), checked by autograd."""
    p = ReactionDiffusionProblem()
    x = torch.linspace(-1.9, 1.9, 60, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    u = torch.sin(p.omega * x) ** 3
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True)[0]
    f_ref = p.true_params["D"] * u_xx + p.true_params["kappa"] * torch.tanh(u)
    assert torch.allclose(p.source_term(x).double(), f_ref, atol=1e-6)


def test_reaction_diffusion_dataset_and_losses():
    p = ReactionDiffusionProblem(inverse_init=[0.1])
    data = p.make_dataset(n_colloc=30, n_bc=4, n_ic=0, n_val=10, n_measu=5, device=DEVICE)
    assert data["x_bc"].tolist() == [[-2.0]] * 2 + [[2.0]] * 2
    out = p.pde_losses(_model(p), data, DEVICE)
    assert len(out) == 8 and all(torch.isfinite(t) for t in out[:6])


def test_van_der_pol_reference_and_dataset():
    p = VanDerPolProblem(t_final=2.0, dt=0.01)
    t, sol = p.reference_solution(device=DEVICE)
    assert t.shape == (201, 1) and sol.shape == (201, 2)
    assert math.isclose(float(sol[0, 0]), p.x0) and math.isclose(float(sol[0, 1]), p.y0)
    data = p.make_dataset(n_colloc=30, n_bc=0, n_ic=1, n_val=20, n_measu=7, device=DEVICE)
    assert data["x_measu"].shape == (7, 1) and data["y_measu"].shape == (7, 2)
    assert data["x_ic"].tolist() == [[0.0]] and data["y_ic"].tolist() == [[0.0, -1.0]]
    out = p.pde_losses(_model(p), data, DEVICE)
    assert len(out) == 8 and all(torch.isfinite(t) for t in out[:6])


def test_van_der_pol_rejects_bad_init():
    with pytest.raises(ValueError):
        VanDerPolProblem(inverse_init=[0.5])


def test_registry_get_and_errors():
    assert isinstance(get_problem("laplace", {"in_dim": 2}), LaplaceProblem)
    with pytest.raises(ValueError):
        get_problem("no_such", {})
    with pytest.raises(ValueError):
        get_problem("laplace", {"not_an_argument": 1})


def test_register_custom_problem():
    class Dummy(Problem):
        name = "dummy"

    register_problem("dummy_test_problem", Dummy)
    try:
        assert isinstance(get_problem("DUMMY_TEST_PROBLEM", {}), Dummy)
        with pytest.raises(ValueError):
            register_problem("dummy_test_problem", Dummy)
        with pytest.raises(TypeError):
            register_problem("x", object)
    finally:
        PROBLEM_REGISTRY.pop("dummy_test_problem", None)
