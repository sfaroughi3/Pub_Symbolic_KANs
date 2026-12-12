"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.utils.device
Description: Selection of the compute device shared by all modules.

The original implementation chose the device once at import time with the
priority Apple MPS > CUDA > CPU and set the default tensor dtype to float32.
That behaviour is kept as the default ("auto").  In addition, the device can
be overridden explicitly through ``set_device`` (used by the experiment
runner when ``TrainingConfig.device`` is not "auto") or through the
environment variable ``SYMKAN_DEVICE`` (e.g. ``SYMKAN_DEVICE=cpu``).

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import os
from typing import Optional

import torch

__all__ = ["resolve_device", "set_device", "get_device"]

_DEVICE: Optional[torch.device] = None


def resolve_device(spec: Optional[str] = "auto") -> torch.device:
    """
    Translate a device specification into a ``torch.device``.

    Parameters
    ----------
    spec : "auto" (default) reproduces the original automatic choice
        (MPS if available, else CUDA if available, else CPU).  Any other
        string is passed to ``torch.device`` (e.g. "cpu", "cuda", "cuda:1",
        "mps") after checking that the backend is actually available.
    """
    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    try:
        device = torch.device(spec)
    except RuntimeError as exc:  # unknown device string
        raise ValueError(f"Invalid device specification '{spec}': {exc}") from exc

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Device 'cuda' requested but CUDA is not available on this machine.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Device 'mps' requested but Apple MPS is not available on this machine.")
    return device


def set_device(spec: Optional[str] = "auto") -> torch.device:
    """Select the device used by the package from now on and return it."""
    global _DEVICE
    _DEVICE = resolve_device(spec)
    return _DEVICE


def get_device() -> torch.device:
    """Return the device currently used by the package."""
    assert _DEVICE is not None  # set at import time below
    return _DEVICE


# --- module initialisation (mirrors the original import-time behaviour) ---
torch.set_default_dtype(torch.float32)
set_device(os.environ.get("SYMKAN_DEVICE", "auto"))
