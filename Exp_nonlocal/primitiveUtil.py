"""Symbolic--KAN: Kolmogorov-Arnold Networks with Discrete Symbolic Structure  
   for Interpretable Learning

DEVELOPED AT:  
    Department of Chemical Engineering  
    University of Utah, Salt Lake City  
    Utah 84112, USA  

ORIGINAL AUTHOR:  
    Prof. Salah A. Faroughi  

CODE MODIFICATIONS AND IMPROVEMENTS:  
    Dr. Farinaz Mostajeran  


MIT License

Copyright (c) 2024 Prof. Salah A. Faroughi  


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


import torch
from typing import Union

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

    # ------------------------------------------------------------------
    # 1) NUMERICAL EVALUATION
    # ------------------------------------------------------------------
    @staticmethod
    def apply(kind: str,
              z: torch.Tensor) -> torch.Tensor:
        """
        Evaluate primitive 'kind' at z, then apply amp * y + bias.
        This matches your original pattern.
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
            # your original log1p(sqrt(z^2 + eps))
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

