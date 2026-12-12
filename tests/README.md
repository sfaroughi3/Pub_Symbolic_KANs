# Tests

Lightweight checks that run in well under a minute on a CPU and need no data
downloads or GPU:

| File | What it checks |
|---|---|
| `test_imports.py` | every module imports; `__all__` names exist; built-in problems are registered; Agg backend |
| `test_config.py` | preset values equal the original `config.py`; validation errors; JSON round trip; overrides |
| `test_primitives.py` | every primitive evaluates to finite values; a few exact values; formatting helpers |
| `test_model.py` | forward shapes, straight-through Top-1, schedules, penalties, edge-mask freezing, and that the faithful symbolic evaluator reproduces a hardened network |
| `test_problems.py` | the Laplace cases satisfy `f = -Δu` and the reaction-diffusion source satisfies its definition (autograd checks); dataset shapes; residual losses are finite; registry |
| `test_training_smoke.py` | a 6-epoch end-to-end run writes every expected output file |

Run with `pytest` from the project root (after `pip install -e ".[dev]"`).
The tests force the CPU device (`SYMKAN_DEVICE=cpu`).  They do **not**
verify the scientific results of a full-length run.
