"""
Example 3 - 1D reaction-diffusion (inverse problem)
==================================================

What it demonstrates
    Learning u(x) and the reaction coefficient kappa of
        D u_xx + kappa tanh(u) = f(x)   on [-L, L],   u_true = sin^3(omega x)
    from boundary values, the PDE residual and interior measurements.
    D stays fixed at its true value.

Inputs / configuration
    Preset ``get_config("reaction_diffusion")``; no input files.
    The source term f is built from u_true with the true parameters so that
    u_true solves the equation exactly.

Outputs
    results/reaction_diffusion/run_<timestamp>_seed<seed>/ with
    inverse_params.json and solution_pde1d_u_and_error.png|pdf in addition
    to the common files.

How to run
    python examples/example_03_reaction_diffusion.py
"""

from symkan import get_config, run_seeds

# ----------------------------------------------------------------------------
# Safe to modify
# ----------------------------------------------------------------------------
RESULTS_DIR = "results"
SEEDS = [11]
N_MEASUREMENTS = 100          # 50 and 100 were used in the original experiments
KAPPA_INIT = 0.1              # initial guess for kappa (true value 0.7)
LIB = ("sin", "cos", "exp")   # primitive library (names in symkan.primitives.PrimitiveLibrary.KNOWN_KINDS)
DEVICE = "auto"

cfg = get_config(
    "reaction_diffusion",
    results_dir=RESULTS_DIR,
    seeds=SEEDS,
    problem={"inverse_init": [KAPPA_INIT]},
    data={"n_measu": N_MEASUREMENTS},
    model={"lib": LIB},
    training={"device": DEVICE},
)

if __name__ == "__main__":
    for s in run_seeds(cfg):
        print(f"seed={s['seed']}  rel_err={s['rel_err']:.3e}  learned kappa={s['learned_kappa']:.4f} (true 0.7)")
