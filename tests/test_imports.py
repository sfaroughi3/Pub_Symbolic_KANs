"""Import checks: every public module imports and exposes its API."""

import importlib

import pytest

MODULES = [
    "symkan",
    "symkan.config",
    "symkan.cli",
    "symkan.experiment",
    "symkan.primitives",
    "symkan.models",
    "symkan.models.network",
    "symkan.models.selection",
    "symkan.problems",
    "symkan.problems.base",
    "symkan.problems.laplace",
    "symkan.problems.van_der_pol",
    "symkan.problems.reaction_diffusion",
    "symkan.problems.registry",
    "symkan.symbolic",
    "symkan.symbolic.audit",
    "symkan.symbolic.export",
    "symkan.training",
    "symkan.training.metrics",
    "symkan.training.trainer",
    "symkan.utils",
    "symkan.utils.device",
    "symkan.utils.logging",
    "symkan.visualization",
    "symkan.visualization.style",
    "symkan.visualization.loss_plots",
    "symkan.visualization.solution_plots",
    "symkan.visualization.architecture_plots",
    "symkan.visualization.network_graph",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    mod = importlib.import_module(name)
    for public in getattr(mod, "__all__", []):
        assert hasattr(mod, public), f"{name}.__all__ lists missing name {public}"


def test_top_level_api():
    import symkan

    for name in ("get_config", "run_seeds", "run_experiment", "train_symkan", "SymbolicKAN",
                 "Problem", "register_problem", "PrimitiveLibrary", "__version__"):
        assert hasattr(symkan, name)


def test_builtin_problems_registered():
    from symkan.problems import available_problems

    assert available_problems() == ["laplace", "reaction_diffusion", "van_der_pol"]


def test_matplotlib_backend_is_agg():
    import matplotlib

    import symkan.visualization  # noqa: F401

    assert matplotlib.get_backend().lower() == "agg"
