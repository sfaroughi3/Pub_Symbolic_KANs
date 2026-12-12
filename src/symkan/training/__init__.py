"""Training procedure (Adam with temperature annealing -> architecture snap -> LBFGS)."""

from symkan.training.metrics import relative_error
from symkan.training.trainer import train_symkan

__all__ = ["train_symkan", "relative_error"]
