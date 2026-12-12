"""Shared pytest fixtures: force the CPU device so tests are machine-independent."""

import os

import pytest

os.environ.setdefault("SYMKAN_DEVICE", "cpu")

torch = pytest.importorskip("torch")  # the whole suite needs torch


@pytest.fixture(autouse=True)
def _cpu_device():
    from symkan.utils.device import set_device

    set_device("cpu")
    yield


@pytest.fixture
def tiny_config():
    """A valid configuration that trains in a few seconds on a CPU."""
    from symkan.config import get_config

    return get_config(
        "reaction_diffusion",
        data={"n_colloc": 64, "n_val": 32, "n_measu": 16, "n_bc": 4},
        model={"hidden_units": 3, "edges_per_unit": 2, "num_blocks": 2},
        training={"epochs": 6, "adam_epochs": 4, "lbfgs_steps": 2, "lbfgs_max_iter": 2,
                  "print_every": 2, "ckpt_every": 0, "device": "cpu"},
    )
