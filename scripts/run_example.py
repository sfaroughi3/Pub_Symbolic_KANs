"""
Standalone entry point, the counterpart of the original ``python run.py``.

    python scripts/run_example.py                        # laplace preset, seed 11
    python scripts/run_example.py --example van_der_pol
    python scripts/run_example.py --seed 22 --seed 33
    python scripts/run_example.py --config results/laplace/run_.../config.json

It simply forwards to ``symkan.cli.main`` (also installed as ``symkan-run``).
"""

import sys

from symkan.cli import main

if __name__ == "__main__":
    sys.exit(main())
