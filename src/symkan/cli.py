"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.cli
Description: Command-line entry point (installed as ``symkan-run``), the
counterpart of the original ``python run.py``::

    symkan-run                                  # laplace preset, seed 11
    symkan-run --example van_der_pol            # another preset
    symkan-run --seed 22 --seed 33              # two runs
    symkan-run --results-dir /data/runs --device cpu
    symkan-run --config my_config.json          # a saved ExperimentConfig

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from symkan.config import ConfigError, ExperimentConfig, available_examples, get_config
from symkan.experiment import run_seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="symkan-run",
        description="Run one Symbolic-KAN example (presets in symkan.config; see docs/customization.md).",
    )
    parser.add_argument("--example", default=None, choices=available_examples(),
                        help="preset example to run (default: laplace, or the example of --config)")
    parser.add_argument("--config", default=None, metavar="JSON",
                        help="path to a config.json saved by a previous run or by ExperimentConfig.save_json")
    parser.add_argument("--seed", type=int, action="append", default=None,
                        help="override the seed list (repeat for several seeds)")
    parser.add_argument("--results-dir", default=None, help="override results_dir")
    parser.add_argument("--device", default=None, help='override training.device ("auto", "cpu", "cuda", "mps", ...)')
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument("--adam-epochs", type=int, default=None, help="override training.adam_epochs")
    parser.add_argument("--lbfgs-steps", type=int, default=None, help="override training.lbfgs_steps")
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    if args.config:
        cfg = ExperimentConfig.load_json(args.config)
        if args.example and args.example != cfg.example:
            raise ConfigError(f"--example {args.example} conflicts with the example '{cfg.example}' in {args.config}.")
    else:
        cfg = get_config(args.example or "laplace")

    overrides = {}
    if args.seed:
        overrides["seeds"] = tuple(args.seed)
    if args.results_dir:
        overrides["results_dir"] = args.results_dir
    training = {}
    if args.device:
        training["device"] = args.device
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.adam_epochs is not None:
        training["adam_epochs"] = args.adam_epochs
    if args.lbfgs_steps is not None:
        training["lbfgs_steps"] = args.lbfgs_steps
    if training:
        overrides["training"] = training
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg.validate()


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ConfigError as exc:
        build_parser().error(str(exc))
        return 2  # pragma: no cover (argparse exits)
    run_seeds(cfg)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
