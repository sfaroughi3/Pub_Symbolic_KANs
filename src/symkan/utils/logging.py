"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.utils.logging
Description: Run logger.  Every message goes to the console and, once
``set_log_path`` has been called, is appended verbatim to the run's
``train.log`` file.

The original code implemented this with ``print`` plus a manual file append.
The same two functions (``log_print``, ``set_log_path``) are kept as the
public interface, but they are now backed by Python's ``logging`` module so
that users can attach their own handlers or silence the console output.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

__all__ = ["LOGGER_NAME", "get_logger", "configure_console_logging", "set_log_path", "log_print"]

LOGGER_NAME = "symkan"

_logger = logging.getLogger(LOGGER_NAME)
_file_handler: Optional[logging.FileHandler] = None
_console_handler: Optional[logging.StreamHandler] = None


def get_logger() -> logging.Logger:
    """Return the package logger (name ``"symkan"``)."""
    return _logger


def configure_console_logging(enabled: bool = True) -> None:
    """Enable or disable plain-text console output of the package logger."""
    global _console_handler
    if enabled and _console_handler is None:
        _console_handler = logging.StreamHandler(sys.stdout)
        _console_handler.setFormatter(logging.Formatter("%(message)s"))
        _logger.addHandler(_console_handler)
    elif not enabled and _console_handler is not None:
        _logger.removeHandler(_console_handler)
        _console_handler = None


def set_log_path(path: Optional[Union[str, Path]]) -> None:
    """
    Set the text file that ``log_print`` appends to (one per run).

    Passing ``None`` detaches the current file.  The parent directory is
    created if needed.
    """
    global _file_handler
    if _file_handler is not None:
        _logger.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    _file_handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_file_handler)


def log_print(*args: object) -> None:
    """Print to the console and append the same line to the run log."""
    msg = " ".join(str(a) for a in args)
    _logger.info(msg)


# --- module initialisation ---
_logger.setLevel(logging.INFO)
_logger.propagate = False  # avoid duplicate lines if the root logger is configured
configure_console_logging(True)
