"""
Problem definitions (equation, source term, boundary/initial conditions,
reference solution, sample points, residual losses) for the Symbolic-KAN
physics-informed solver.

Importing this package registers the three built-in examples:

    "laplace"            -> LaplaceProblem
    "van_der_pol"        -> VanDerPolProblem
    "reaction_diffusion" -> ReactionDiffusionProblem

To add your own problem, subclass ``Problem`` and call
``register_problem("my_name", MyProblem)`` (see ``examples/example_04_custom_problem.py``).
"""

from symkan.problems.base import Problem, grad, mse_or_zero
from symkan.problems.laplace import LAPLACE_CASES, LaplaceProblem
from symkan.problems.reaction_diffusion import ReactionDiffusionProblem
from symkan.problems.registry import PROBLEM_REGISTRY, available_problems, get_problem, register_problem
from symkan.problems.van_der_pol import VanDerPolProblem

register_problem("laplace", LaplaceProblem)
register_problem("van_der_pol", VanDerPolProblem)
register_problem("reaction_diffusion", ReactionDiffusionProblem)

__all__ = [
    "Problem",
    "grad",
    "mse_or_zero",
    "LaplaceProblem",
    "LAPLACE_CASES",
    "VanDerPolProblem",
    "ReactionDiffusionProblem",
    "PROBLEM_REGISTRY",
    "register_problem",
    "available_problems",
    "get_problem",
]
