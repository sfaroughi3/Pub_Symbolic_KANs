"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.training.metrics
Description: Validation metric used during training (relative L2 error
averaged over the output components), taken verbatim from
``symKanTraining.py``.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import torch

__all__ = ["relative_error"]


# ==========================================================
# Relative error metric (averaged over output components)
# ==========================================================
def relative_error(y_pred, y_true):
    """||y_pred - y_true|| / ||y_true||, averaged over the output columns."""
    errors = []
    for i in range(y_pred.shape[1]):
        num = torch.norm(y_pred[:, i:i + 1] - y_true[:, i:i + 1])
        den = torch.norm(y_true[:, i:i + 1]) + 1e-12
        errors.append((num / den).item())
    return sum(errors) / len(errors)

