"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.primitives
Description: Library of scalar primitive functions phi(z) that can be
selected on the edges of a Symbolic-KAN, together with their plain-text
and LaTeX formatting used for the symbolic export.

This module implements part of the methodology described in the paper.
The scientific formulation and computational logic are based on the
original research implementation (``primitiveUtil.py``).  The only
additions are ``KNOWN_KINDS`` / ``is_known`` (used to validate the
primitive library chosen in the configuration) and type hints.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

from typing import Tuple, Union

import torch

__all__ = ["PrimitiveLibrary", "Number"]

Number = Union[float, int]


class PrimitiveLibrary:
    """
    Library of scalar primitives used in SymbolicKAN.
    Provides:
      - numerical evaluation
      - compact string formatting
      - LaTeX formatting
    """

    EPS = 1e-6

    #: Names accepted by ``apply``.  "id" and "x" are synonyms.
    KNOWN_KINDS: Tuple[str, ...] = (
        "id", "x", "zero", "const",
        "x2", "x3", "x4", "x5", "sqrtx",
        "abs", "sign", "relu", "softplus", "sigmoid", "swish",
        "sin", "cos", "tan",
        "tanh", "sinh", "cosh", "sech",
        "exp", "exp_m1", "log", "log1p",
        "inv", "rsqrt", "gauss", "lorentz",
        "elu", "softsign",
    )

    @classmethod
    def is_known(cls, kind: str) -> bool:
        """True if ``kind`` is a primitive name that ``apply`` understands."""
        return kind in cls.KNOWN_KINDS

    # ------------------------------------------------------------------
    # 1) NUMERICAL EVALUATION
    # ------------------------------------------------------------------
    @staticmethod
    def apply(kind: str,
              z: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the base function of primitive 'kind' at z.
        (The affine output transform amp * y + bias is applied by the caller,
        see ``SymbolicPrimitive.forward``.)
        """
        k = kind
        eps = PrimitiveLibrary.EPS

        if k in ("id", "x"):
            y = z
        elif k == "zero":
            y = 0 * z
        elif k == "const":
            y = torch.ones_like(z)

        # ---- polynomials ----
        elif k == "x2":
            y = z ** 2
        elif k == "x3":
            y = z ** 3
        elif k == "x4":
            y = z ** 4
        elif k == "x5":
            y = z ** 5
        elif k == "sqrtx":
            # smooth version of sqrt(|z|)
            y = torch.sqrt(z.abs() + eps)

        # ---- elementary nonlinearities ----
        elif k == "abs":
            y = z.abs()
        elif k == "sign":
            y = z.sign()
        elif k == "relu":
            y = torch.relu(z)
        elif k == "softplus":
            y = torch.nn.functional.softplus(z)
        elif k == "sigmoid":
            y = torch.sigmoid(z)
        elif k == "swish":
            y = z * torch.sigmoid(z)

        # ---- trigonometric ----
        elif k == "sin":
            y = torch.sin(z)
        elif k == "cos":
            y = torch.cos(z)
        elif k == "tan":
            # clamp to avoid singularities near (pi/2 + k*pi)
            y = torch.tan(torch.clamp(z, -1.4, 1.4))

        # ---- hyperbolic ----
        elif k == "tanh":
            y = torch.tanh(z)
        elif k == "sinh":
            y = torch.sinh(torch.clamp(z, -4.0, 4.0))
        elif k == "cosh":
            y = torch.cosh(torch.clamp(z, -4.0, 4.0))
        elif k == "sech":
            y = 1.0 / torch.cosh(torch.clamp(z, -4.0, 4.0))

        # ---- exponential / log ----
        elif k == "exp":
            y = torch.exp(torch.clamp(z, -6.0, 6.0))
        elif k == "exp_m1":
            y = torch.expm1(torch.clamp(z, -6.0, 6.0))
        elif k == "log":
            # log|z| with epsilon
            y = torch.log(z.abs() + eps)
        elif k == "log1p":
            # log1p(sqrt(z^2 + eps)) as in the original implementation
            y = torch.log1p(torch.sqrt(z * z + eps))

        # ---- rational / inverse-like ----
        elif k == "inv":
            # 1 / (z + eps * sign(z)) to avoid 0
            y = 1.0 / (z + eps * z.sign())
        elif k == "rsqrt":
            # 1 / sqrt(z^2 + eps)
            y = 1.0 / torch.sqrt(z * z + eps)
        elif k == "gauss":
            # Gaussian bump: exp(-z^2)
            y = torch.exp(-z * z)
        elif k == "lorentz":
            # 1 / (1 + z^2)
            y = 1.0 / (1.0 + z * z)

        # ---- piecewise-ish popular NN activations ----
        elif k == "elu":
            y = torch.nn.functional.elu(z)
        elif k == "softsign":
            y = z / (1.0 + z.abs())

        # ---- fallback ----
        else:
            raise ValueError(f"Unknown primitive kind: {k}")

        return  y

    # ------------------------------------------------------------------
    # helpers for formatting
    # ------------------------------------------------------------------
    @staticmethod
    def _to_float(v: Union[Number, torch.Tensor]) -> float:
        if isinstance(v, torch.Tensor):
            return float(v.detach().cpu().item())
        return float(v)

    @staticmethod
    def _fnum(v, tol=1e-12):
        if abs(v) < tol: return "0"
        s = f"{v:.6g}"
        return s
    # ------------------------------------------------------------------
    # 2) COMPACT STRING FORMAT (human-readable, not strict LaTeX)
    # ------------------------------------------------------------------
    @staticmethod

    def primitive_params_to_str(kind: str,
                                gamma: Union[Number, torch.Tensor],
                                beta: Union[Number, torch.Tensor],
                                amp: Union[Number, torch.Tensor],
                                bias: Union[Number, torch.Tensor],
                                var: str = "x") -> str:
        """
        Plain-text representation:
            amp * [ base(gamma * var + beta) ] bias
        Example:
            +0.7 * [sin(+2.08*x-0.213)] +0
         only ASCII.
        """
        def fmt(v):
            # ensure float, signed, compact
            return f"{float(v):+.3g}"

        # affine input z = gamma * x + beta  (plain text)
        #z = f"{fmt(gamma)}*{var}{fmt(beta)}"
        z = f"{fmt(gamma)}*({var}){fmt(beta)}"

        k = kind

        # -------- base function for each primitive (plain text) --------
        if k in ("id", "x"):
            base = z
        elif k == "zero":
            base = "0"
        elif k == "const":
            base = "1"

        # polynomials
        elif k == "x2":
            base = f"({z})^2"
        elif k == "x3":
            base = f"({z})^3"
        elif k == "x4":
            base = f"({z})^4"
        elif k == "x5":
            base = f"({z})^5"
        elif k == "sqrtx":
            base = f"sqrt(abs({z}))"

        # elementary nonlinearities
        elif k == "abs":
            base = f"abs({z})"
        elif k == "sign":
            base = f"sign({z})"
        elif k == "relu":
            base = f"max(0, {z})"
        elif k == "softplus":
            base = f"log(1 + exp({z}))"
        elif k == "sigmoid":
            base = f"sigmoid({z})"
        elif k == "swish":
            base = f"{z}*sigmoid({z})"

        # trigonometric
        elif k == "sin":
            base = f"sin({z})"
        elif k == "cos":
            base = f"cos({z})"
        elif k == "tan":
            base = f"tan({z})"

        # hyperbolic
        elif k == "tanh":
            base = f"tanh({z})"
        elif k == "sinh":
            base = f"sinh({z})"
        elif k == "cosh":
            base = f"cosh({z})"
        elif k == "sech":
            base = f"sech({z})"

        # exponential / log
        elif k == "exp":
            base = f"exp({z})"
        elif k == "exp_m1":
            base = f"exp({z}) - 1"
        elif k == "log":
            base = f"log(abs({z}) + eps)"
        elif k == "log1p":
            base = f"log(1 + sqrt(({z})^2 + eps))"

        # rational / inverse-like
        elif k == "inv":
            base = f"1/({z} + eps*sign({z}))"
        elif k == "rsqrt":
            base = f"1/sqrt(({z})^2 + eps)"
        elif k == "gauss":
            base = f"exp(-({z})^2)"
        elif k == "lorentz":
            base = f"1/(1 + ({z})^2)"

        # popular NN-ish activations
        elif k == "elu":
            base = f"ELU({z})"
        elif k == "softsign":
            base = f"{z}/(1 + abs({z}))"

        # fallback
        else:
            base = f"{k}({z})"

        return k, base, f"{fmt(amp)} * [{base}] {fmt(bias)}"


    # ------------------------------------------------------------------
    # 3) FULL LaTeX FORMAT
    # ------------------------------------------------------------------
    @staticmethod
    def primitive_to_tex(kind: str,
                         gamma: Union[Number, torch.Tensor],
                         beta: Union[Number, torch.Tensor],
                         amp: Union[Number, torch.Tensor],
                         bias: Union[Number, torch.Tensor],
                         var: str = "x") -> str:
        """
        More rigorous LaTeX expression for the primitive:
          amp * phi(gamma * x + beta) + bias
        """
        def fnum(v: Union[Number, torch.Tensor]) -> str:
            v = PrimitiveLibrary._to_float(v)
            return f"{v:.6g}"

        g = PrimitiveLibrary._to_float(gamma)
        b = PrimitiveLibrary._to_float(beta)
        a = PrimitiveLibrary._to_float(amp)
        c = PrimitiveLibrary._to_float(bias)

        # affine input z = gamma x + beta
        sign_beta = "+" if b >= 0 else ""
        #z = f"{fnum(g)}\\,{var}{sign_beta}{fnum(b)}"
        z = f"{fnum(g)}\\,({var}){sign_beta}{fnum(b)}"

        k = kind

        # base LaTeX for the primitive
        if k in ("id", "x"):
            base = z
        elif k == "zero":
            base = "0"
        elif k == "const":
            base = "1"
        elif k == "x2":
            base = f"\\left({z}\\right)^2"
        elif k == "x3":
            base = f"\\left({z}\\right)^3"
        elif k == "x4":
            base = f"\\left({z}\\right)^4"
        elif k == "x5":
            base = f"\\left({z}\\right)^5"
        elif k == "sqrtx":
            base = f"\\sqrt{{\\left|{z}\\right|}}"

        elif k == "abs":
            base = f"\\left|{z}\\right|"
        elif k == "sign":
            base = f"\\operatorname{{sign}}\\!\\left({z}\\right)"
        elif k == "relu":
            base = f"\\max\\!\\left(0,{z}\\right)"
        elif k == "softplus":
            base = f"\\log\\!\\left(1+e^{{{z}}}\\right)"
        elif k == "sigmoid":
            base = f"\\sigma\\!\\left({z}\\right)"
        elif k == "swish":
            base = f"{z}\\,\\sigma\\!\\left({z}\\right)"

        elif k == "sin":
            base = f"\\sin\\!\\left({z}\\right)"
        elif k == "cos":
            base = f"\\cos\\!\\left({z}\\right)"
        elif k == "tan":
            base = f"\\tan\\!\\left({z}\\right)"

        elif k == "tanh":
            base = f"\\tanh\\!\\left({z}\\right)"
        elif k == "sinh":
            base = f"\\sinh\\!\\left({z}\\right)"
        elif k == "cosh":
            base = f"\\cosh\\!\\left({z}\\right)"
        elif k == "sech":
            base = f"\\operatorname{{sech}}\\!\\left({z}\\right)"

        elif k == "exp":
            base = f"\\exp\\!\\left({z}\\right)"
        elif k == "exp_m1":
            base = f"\\exp\\!\\left({z}\\right)-1"
        elif k == "log":
            base = f"\\log\\!\\left(\\left|{z}\\right|\\right)"
        elif k == "log1p":
            base = f"\\log\\!\\left(1+\\sqrt{{({z})^2+\\varepsilon}}\\right)"

        elif k == "inv":
            base = f"\\frac{{1}}{{{z}+\\varepsilon\\,\\operatorname{{sign}}({z})}}"
        elif k == "rsqrt":
            base = f"\\frac{{1}}{{\\sqrt{{({z})^2+\\varepsilon}}}}"
        elif k == "gauss":
            base = f"\\exp\\!\\left(-({z})^2\\right)"
        elif k == "lorentz":
            base = f"\\frac{{1}}{{1+({z})^2}}"

        elif k == "elu":
            base = f"\\operatorname{{ELU}}\\!\\left({z}\\right)"
        elif k == "softsign":
            base = f"\\frac{{{z}}}{{1+\\left|{z}\\right|}}"

        else:
            base = f"\\mathrm{{{k}}}\\!\\left({z}\\right)"

        # full primitive: amp * base + bias
        # allow amp or bias to be 1/0 without cluttering too much
        if abs(a) < 1e-12:
            expr = f"{fnum(c)}"
        else:
            if abs(c) < 1e-12:
                expr = f"{fnum(a)}\\,{base}"
            else:
                sign_c = "+" if c >= 0 else ""
                expr = f"{fnum(a)}\\,{base}{sign_c}{fnum(c)}"

        return k, base, expr

