"""Plots: loss history, learned vs reference solution, discrete architecture, network graph."""

from symkan.visualization.architecture_plots import (
    collect_unit_edge_alpha_structure,
    plot_alpha_grid_all_units_with_edge_conf,
    plot_gate_bars,
)
from symkan.visualization.loss_plots import plot_loss_history
from symkan.visualization.network_graph import KANVisualizer
from symkan.visualization.solution_plots import (
    plot_pde_solution_1d,
    plot_pde_solution_2d,
    plot_solution,
    plot_vdp_solution,
)

__all__ = [
    "plot_loss_history",
    "plot_solution",
    "plot_pde_solution_1d",
    "plot_pde_solution_2d",
    "plot_vdp_solution",
    "collect_unit_edge_alpha_structure",
    "plot_alpha_grid_all_units_with_edge_conf",
    "plot_gate_bars",
    "KANVisualizer",
]
