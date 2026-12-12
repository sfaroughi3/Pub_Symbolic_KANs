# Examples

Each script is self-contained, imports the installed `symkan` package and
writes to `results/<example>/run_<timestamp>_seed<seed>/` relative to the
current working directory (change `RESULTS_DIR` at the top of the script).

| Script | Problem | Type | Reproduces |
|---|---|---|---|
| `example_01_laplace_poisson.py` | `-Δu = f` on `[0,1]^2` | forward | original `laplace` run (`EXAMPLE = "laplace"`) |
| `example_02_van_der_pol.py` | `x' = a y`, `y' = μ(1-x^b) y - c x` | inverse (a, μ, c) | original `van_der_pol` run |
| `example_03_reaction_diffusion.py` | `D u_xx + κ tanh(u) = f(x)` on `[-2,2]` | inverse (κ) | original `reaction_diffusion` run |
| `example_04_custom_problem.py` | `-u_xx = π² sin(πx)` on `[0,1]` | forward | **template** for adding your own problem (not in the paper) |

Install first (`pip install -e .` from the project root), then

```bash
python examples/example_01_laplace_poisson.py
```

The three paper examples use the original training length (10 800 epochs),
so a full run takes a while; example 1 has a `QUICK = True` switch for a
short sanity run, and all examples accept a `DEVICE` of `"cpu"`, `"cuda"`
or `"mps"`.  The same experiments can also be started from the command line
with `symkan-run --example <name>` (see the project README).
