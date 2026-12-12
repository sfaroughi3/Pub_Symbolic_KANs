"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.problems.registry
Description: Mapping from an example name (``"laplace"``, ``"van_der_pol"``,
``"reaction_diffusion"``, or a user-registered name) to the ``Problem``
class that implements it.  This replaces the fixed if/elif chain of the
original ``get_problem`` so that new problems can be added without editing
the package.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

from symkan.problems.base import Problem

__all__ = ["PROBLEM_REGISTRY", "register_problem", "available_problems", "get_problem"]

#: name -> Problem subclass.  The three built-in examples are registered in
#: ``symkan.problems.__init__``; users add their own with ``register_problem``.
PROBLEM_REGISTRY: Dict[str, Type[Problem]] = {}


def register_problem(name: str, problem_cls: Type[Problem], overwrite: bool = False) -> None:
    """
    Make ``problem_cls`` available under ``name`` (case-insensitive).

    Raises ``ValueError`` if the name is taken and ``overwrite`` is False,
    or ``TypeError`` if the class is not a ``Problem`` subclass.
    """
    key = name.lower()
    if not (isinstance(problem_cls, type) and issubclass(problem_cls, Problem)):
        raise TypeError(f"register_problem('{name}'): expected a subclass of Problem, got {problem_cls!r}.")
    if key in PROBLEM_REGISTRY and not overwrite:
        raise ValueError(f"A problem named '{key}' is already registered; pass overwrite=True to replace it.")
    PROBLEM_REGISTRY[key] = problem_cls


def available_problems() -> List[str]:
    """Names of all registered problems."""
    return sorted(PROBLEM_REGISTRY)


def get_problem(name: str, settings: Dict[str, Any]) -> Problem:
    """
    Build the Problem object for an example name with the ``problem``
    settings of the configuration (passed as keyword arguments to the
    problem's constructor).
    """
    key = name.lower()
    if key not in PROBLEM_REGISTRY:
        raise ValueError(f"Unknown example '{name}'. Choose one of {available_problems()}.")
    problem_cls = PROBLEM_REGISTRY[key]
    try:
        return problem_cls(**dict(settings))
    except TypeError as exc:
        raise ValueError(
            f"Invalid 'problem' settings for example '{key}' ({problem_cls.__name__}): {exc}. "
            f"Check the keys against the constructor of {problem_cls.__name__}."
        ) from exc
