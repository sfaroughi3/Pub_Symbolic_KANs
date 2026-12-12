"""
symkan - Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
Structure for Interpretable Learning, used as a physics-informed PDE/ODE
solver.

Developed at the Department of Chemical Engineering, University of Utah
(Prof. Salah A. Faroughi; code modifications by Dr. Farinaz Mostajeran).
MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi.

Quick start::

    from symkan import get_config, run_seeds
    cfg = get_config("laplace", results_dir="results", seeds=[11])
    run_seeds(cfg)
"""

from symkan.config import (
    AdvancedConfig,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    LossWeights,
    ModelConfig,
    TrainingConfig,
    available_examples,
    get_config,
)
from symkan.experiment import run_experiment, run_seeds
from symkan.models import SymbolicKAN
from symkan.primitives import PrimitiveLibrary
from symkan.problems import Problem, available_problems, get_problem, register_problem
from symkan.training import train_symkan
from symkan.utils import get_device, set_device

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ExperimentConfig", "DataConfig", "ModelConfig", "LossWeights", "TrainingConfig", "AdvancedConfig",
    "ConfigError", "get_config", "available_examples",
    "run_experiment", "run_seeds",
    "SymbolicKAN", "PrimitiveLibrary", "train_symkan",
    "Problem", "get_problem", "register_problem", "available_problems",
    "get_device", "set_device",
]
