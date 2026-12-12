"""
Example 2 - Van der Pol oscillator (inverse problem)
===================================================

What it demonstrates
    Learning the trajectory [x(t), y(t)] of
        dx/dt = a y,   dy/dt = mu (1 - x^b) y - c x
    AND the unknown parameters a, mu, c from 100 noisy-free measurements of
    a reference solution (scipy solve_ivp).  The exponent b stays fixed.

Inputs / configuration
    Preset ``get_config("van_der_pol")``; no input files.  The reference
    solution is computed from ``true_params`` at run time.

Outputs
    results/van_der_pol/run_<timestamp>_seed<seed>/ with, in addition to
    the common files, inverse_params.json (learned / true / initial values),
    solution_vdp_full.png|pdf (time series, phase portrait, 3D trajectory),
    solution_vdp_errors.png|pdf and solution_*.npy arrays.

How to run
    python examples/example_02_van_der_pol.py
"""

from symkan import get_config, run_seeds

# ----------------------------------------------------------------------------
# Safe to modify
# ----------------------------------------------------------------------------
RESULTS_DIR = "results"
SEEDS = [11]
TRUE_PARAMS = {"a": 1.0, "mu": 0.01, "b": 2.15, "c": 1.0}   # used to generate the data
INVERSE_INIT = [0.5, 0.05, 0.5]                            # initial guesses for [a, mu, c]
N_MEASUREMENTS = 100                                       # points sampled from the reference solution
T_FINAL = 50.0
DEVICE = "auto"

cfg = get_config(
    "van_der_pol",
    results_dir=RESULTS_DIR,
    seeds=SEEDS,
    problem={"true_params": TRUE_PARAMS, "inverse_init": INVERSE_INIT, "t_final": T_FINAL},
    data={"n_measu": N_MEASUREMENTS},
    training={"device": DEVICE},
)

if __name__ == "__main__":
    for s in run_seeds(cfg):
        learned = {k[len("learned_"):]: round(v, 4) for k, v in s.items() if k.startswith("learned_")}
        print(f"seed={s['seed']}  rel_err={s['rel_err']:.3e}  learned={learned}  true={TRUE_PARAMS}")
