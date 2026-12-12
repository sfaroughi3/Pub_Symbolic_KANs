"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.visualization.style
Description: Matplotlib backend and global style used by every plotting
module.  Importing ``plt`` from here guarantees that the non-interactive
"Agg" backend is selected before ``matplotlib.pyplot`` is first imported,
exactly as the original ``visUtil.py`` did at import time.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)

# Set to True only if a LaTeX installation is available (the original
# main scripts switched this off after importing visUtil).
plt.rcParams["text.usetex"] = False
plt.rcParams["font.family"] = "serif"

__all__ = ["plt", "matplotlib"]
