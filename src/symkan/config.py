"""
Paper: Symbolic-KAN: Kolmogorov-Arnold Networks with Discrete Symbolic
       Structure for Interpretable Learning
Authors: Prof. Salah A. Faroughi (original author);
         Dr. Farinaz Mostajeran (code modifications and improvements)
Developed at: Department of Chemical Engineering, University of Utah,
              Salt Lake City, Utah 84112, USA

Module: symkan.config
Description: All user-facing settings of an experiment, grouped into small
dataclasses, plus the presets of the three paper examples.

    ExperimentConfig
    ├── example        : "laplace" | "van_der_pol" | "reaction_diffusion" | <registered name>
    ├── problem        : dict  - the mathematics (domain, true parameters, ...)
    ├── data           : DataConfig      - numbers of sample points
    ├── model          : ModelConfig     - network size and primitive library
    ├── loss_weights   : LossWeights     - weights of the loss terms
    ├── training       : TrainingConfig  - optimiser settings (+ device)
    ├── advanced       : AdvancedConfig  - internal selection/hardening settings
    ├── results_dir    : where results/<example>/run_<timestamp>_seed<seed>/ is created
    └── seeds          : one run per seed

Every default value below is the value used in the original ``config.py``
(which in turn documents the values of the original mainAll*_<example>.py
scripts).  ``get_config(example, **overrides)`` returns a validated copy of
a preset with optional overrides, e.g.
``get_config("laplace", seeds=[22], training={"epochs": 2000})``.

MIT License, Copyright (c) 2024 Prof. Salah A. Faroughi
(see the LICENSE file for the full license text)
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple, Union

from symkan.primitives import PrimitiveLibrary
from symkan.problems.registry import available_problems
from symkan.utils.device import resolve_device

__all__ = [
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "LossWeights",
    "TrainingConfig",
    "AdvancedConfig",
    "ExperimentConfig",
    "EXAMPLE_PRESETS",
    "available_examples",
    "get_config",
]


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


# ---------------------------------------------------------------------------
# Section dataclasses
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    """Numbers of sample points (meaning depends on the problem, see its docstring)."""

    n_colloc: int = 10000   #: interior collocation points (PDE/ODE residual)
    n_bc: int = 0           #: boundary points
    n_ic: int = 0           #: initial-condition points
    n_measu: int = 0        #: interior measurement points (inverse problems)
    n_val: int = 512        #: validation points

    def validate(self) -> None:
        for name in ("n_colloc", "n_bc", "n_ic", "n_measu", "n_val"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ConfigError(f"data.{name} must be a non-negative integer, got {v!r}.")
        if self.n_colloc == 0:
            raise ConfigError("data.n_colloc must be positive (the PDE residual needs collocation points).")
        if self.n_val == 0:
            raise ConfigError("data.n_val must be positive (validation metrics need points).")


@dataclass
class ModelConfig:
    """Network size and primitive library."""

    lib: Tuple[str, ...] = ("sin", "cos", "exp", "x", "x2", "const", "sinh", "cosh")
    hidden_units: int = 6
    edges_per_unit: int = 3
    num_blocks: int = 4

    def __post_init__(self) -> None:
        self.lib = tuple(self.lib)

    def validate(self) -> None:
        for name in ("hidden_units", "edges_per_unit", "num_blocks"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ConfigError(f"model.{name} must be a positive integer, got {v!r}.")
        if len(self.lib) == 0:
            raise ConfigError("model.lib must contain at least one primitive name.")
        unknown = [k for k in self.lib if not PrimitiveLibrary.is_known(k)]
        if unknown:
            raise ConfigError(
                f"model.lib contains unknown primitive(s) {unknown}. "
                f"Known names: {list(PrimitiveLibrary.KNOWN_KINDS)}."
            )


@dataclass
class LossWeights:
    """Weights of the loss terms:  w_data*mse + w_pde*pde + w_bc*bc + w_ic*ic."""

    w_pde: float = 0.1
    w_bc: float = 1.0
    w_data: float = 1.0
    w_ic: float = 0.0

    def validate(self) -> None:
        for name in ("w_pde", "w_bc", "w_data", "w_ic"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise ConfigError(f"loss_weights.{name} must be a non-negative number, got {v!r}.")


@dataclass
class TrainingConfig:
    """Optimiser settings shared by all examples."""

    epochs: int = 10800        #: total planned epochs (Adam + LBFGS)
    adam_epochs: int = 10500   #: Adam epochs before switching to LBFGS
    lbfgs_steps: int = 500     #: LBFGS outer steps (early stopping may end sooner)
    lbfgs_max_iter: int = 15   #: LBFGS inner iterations per step
    lr: float = 5e-3
    use_lbfgs: bool = True
    print_every: int = 100     #: log every N Adam epochs
    ckpt_every: int = 400      #: save model_adam_epoch<N>.pt every N epochs (0 = never)
    device: str = "auto"       #: "auto" (MPS > CUDA > CPU, as in the original), "cpu", "cuda", "mps", ...

    def validate(self) -> None:
        for name in ("epochs", "adam_epochs", "lbfgs_max_iter", "print_every"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ConfigError(f"training.{name} must be a positive integer, got {v!r}.")
        for name in ("lbfgs_steps", "ckpt_every"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ConfigError(f"training.{name} must be a non-negative integer, got {v!r}.")
        if not isinstance(self.lr, (int, float)) or self.lr <= 0:
            raise ConfigError(f"training.lr must be a positive number, got {self.lr!r}.")
        if not isinstance(self.use_lbfgs, bool):
            raise ConfigError("training.use_lbfgs must be True or False.")
        try:
            resolve_device(self.device)
        except ValueError as exc:
            raise ConfigError(f"training.device: {exc}") from exc


@dataclass
class AdvancedConfig:
    """
    Internal settings of the Symbolic-KAN selection procedure.  The values
    are the ones used in all original experiments; leave them unchanged
    unless you know the method well.
    """

    # Gumbel-softmax temperature schedule
    tau_start: float = 4.0
    tau_end: float = 0.2
    drop_tau_to: float = 0.1
    hard_gumbel: bool = False
    # primitive selection penalty ramp
    sel_w_start: float = 0.0
    sel_w_end: float = 5e-1
    entropy_weight: float = 0.9
    nms_weight: float = 0.9
    sel_start_frac: float = 0.5
    unit_gate_w: float = 1e-4
    # architecture hardening before/inside LBFGS
    middle_lbfgs_harden: bool = False   #: original name: Middle_LBFGS_harden
    do_logit_snap: bool = True
    freeze_edges_for_lbfgs: bool = True
    # which parameters are trainable
    residual: bool = True
    train_proj_b: bool = True
    train_prim_beta: bool = False
    train_prim_bias: bool = True
    train_readout_bias: bool = False
    use_unit_gates: bool = False

    def validate(self) -> None:
        for name in ("tau_start", "tau_end", "drop_tau_to"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or v <= 0:
                raise ConfigError(f"advanced.{name} must be a positive number, got {v!r}.")
        for name in ("sel_w_start", "sel_w_end", "entropy_weight", "nms_weight", "unit_gate_w"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or v < 0:
                raise ConfigError(f"advanced.{name} must be a non-negative number, got {v!r}.")
        if not (0.0 <= self.sel_start_frac <= 1.0):
            raise ConfigError(f"advanced.sel_start_frac must lie in [0, 1], got {self.sel_start_frac!r}.")
        for name in ("hard_gumbel", "middle_lbfgs_harden", "do_logit_snap", "freeze_edges_for_lbfgs",
                     "residual", "train_proj_b", "train_prim_beta", "train_prim_bias",
                     "train_readout_bias", "use_unit_gates"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"advanced.{name} must be True or False.")


# Legacy key of the original config.py -> dataclass field name.
_ADVANCED_KEY_ALIASES = {"Middle_LBFGS_harden": "middle_lbfgs_harden"}


# ---------------------------------------------------------------------------
# Full experiment configuration
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    """Everything needed to run one example (see the module docstring)."""

    example: str
    problem: Dict[str, Any] = field(default_factory=dict)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    advanced: AdvancedConfig = field(default_factory=AdvancedConfig)
    results_dir: str = "results"            #: results/<example>/run_<timestamp>_seed<seed>/
    seeds: Tuple[int, ...] = (11,)          #: one run per seed, e.g. (11, 22, 33)

    def __post_init__(self) -> None:
        self.example = str(self.example).lower()
        self.problem = dict(self.problem)
        self.seeds = tuple(self.seeds)
        self.results_dir = str(self.results_dir)

    # ---- validation ----
    def validate(self) -> "ExperimentConfig":
        """Check all sections; raise ``ConfigError`` with a clear message on failure."""
        if self.example not in available_problems():
            raise ConfigError(f"Unknown example '{self.example}'. Choose one of {available_problems()}.")
        if not self.seeds:
            raise ConfigError("seeds must contain at least one integer.")
        for s in self.seeds:
            if not isinstance(s, int) or isinstance(s, bool):
                raise ConfigError(f"seeds must be integers, got {s!r}.")
        if not self.results_dir:
            raise ConfigError("results_dir must be a non-empty path.")
        for section in (self.data, self.model, self.loss_weights, self.training, self.advanced):
            section.validate()
        return self

    # ---- conversion ----
    def to_dict(self) -> Dict[str, Any]:
        """Plain nested dictionary (JSON-serialisable; tuples become lists)."""
        d = dataclasses.asdict(self)
        d["model"]["lib"] = list(self.model.lib)
        d["seeds"] = list(self.seeds)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ExperimentConfig":
        """Inverse of ``to_dict`` (also accepts the legacy ``Middle_LBFGS_harden`` key)."""
        d = dict(d)
        adv = {_ADVANCED_KEY_ALIASES.get(k, k): v for k, v in dict(d.get("advanced", {})).items()}
        return cls(
            example=d["example"],
            problem=dict(d.get("problem", {})),
            data=DataConfig(**d.get("data", {})),
            model=ModelConfig(**d.get("model", {})),
            loss_weights=LossWeights(**d.get("loss_weights", {})),
            training=TrainingConfig(**d.get("training", {})),
            advanced=AdvancedConfig(**adv),
            results_dir=d.get("results_dir", "results"),
            seeds=tuple(d.get("seeds", (11,))),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_overrides(self, **overrides: Any) -> "ExperimentConfig":
        """
        Return a deep copy with overrides applied.  A section (``data``,
        ``model``, ``loss_weights``, ``training``, ``advanced``, ``problem``)
        may be given as a dict that is merged into the existing values, or as
        a complete object.  Scalar fields (``results_dir``, ``seeds``,
        ``example``) are replaced.
        """
        cfg = copy.deepcopy(self)
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise ConfigError(f"Unknown configuration key '{key}'. Valid keys: {[f.name for f in dataclasses.fields(cfg)]}.")
            current = getattr(cfg, key)
            if key == "problem":
                setattr(cfg, key, {**current, **dict(value)})
            elif dataclasses.is_dataclass(current) and isinstance(value, Mapping):
                value = {_ADVANCED_KEY_ALIASES.get(k, k): v for k, v in value.items()} if key == "advanced" else dict(value)
                bad = [k for k in value if k not in {f.name for f in dataclasses.fields(current)}]
                if bad:
                    raise ConfigError(f"Unknown key(s) {bad} in section '{key}'.")
                setattr(cfg, key, dataclasses.replace(current, **value))
            else:
                setattr(cfg, key, value)
        cfg.__post_init__()
        return cfg


# ---------------------------------------------------------------------------
# Presets of the three paper examples (values of the original config.py)
# ---------------------------------------------------------------------------
def _laplace_preset() -> ExperimentConfig:
    """Example 1: Laplace / Poisson equation  -Laplacian(u) = f  on [0,1]^d (forward problem)."""
    return ExperimentConfig(
        example="laplace",
        problem={
            "in_dim": 2,                      # spatial dimension d (>= 2)
            # Reference solution and source term (defined in symkan.problems.laplace.LAPLACE_CASES):
            #   "poisson_sin_sin"  : u = sin(pi x) sin(pi y),  f = 2 pi^2 sin(pi x) sin(pi y)
            #   "laplace_sin_sinh" : u = sin(pi x) sinh(pi y), f = 0   (the original example)
            "case": "poisson_sin_sin",
            "bc_noise_std": 0.01,             # noise added to the top and right boundary values
        },
        data=DataConfig(n_colloc=10000, n_bc=400, n_ic=0, n_measu=0, n_val=512),
        model=ModelConfig(lib=("sin", "cos", "exp", "x", "x2", "const", "sinh", "cosh"),
                          hidden_units=6, edges_per_unit=3, num_blocks=4),
        loss_weights=LossWeights(w_pde=0.1, w_bc=1.0, w_data=1.0, w_ic=0.0),
    )


def _van_der_pol_preset() -> ExperimentConfig:
    """Example 2: Van der Pol oscillator, inverse problem (learns a, mu, c)."""
    return ExperimentConfig(
        example="van_der_pol",
        problem={
            "true_params": {"a": 1.0, "mu": 0.01, "b": 2.15, "c": 1.0},  # used to generate the data
            "inverse_init": [0.5, 0.05, 0.5],   # initial guesses for the learned [a, mu, c]; b stays fixed
            "x0": 0.0, "y0": -1.0,              # initial condition
            "t_final": 50.0,                    # time domain [0, t_final]
            "dt": 0.01,                         # step of the reference ODE solution
        },
        data=DataConfig(n_colloc=10000, n_bc=0, n_ic=1, n_measu=100, n_val=512),
        model=ModelConfig(lib=("sin", "cos", "exp", "x", "id"),
                          hidden_units=6, edges_per_unit=3, num_blocks=4),
        # w_ic = 0 as in the original script: the initial state is enforced through the data term
        loss_weights=LossWeights(w_pde=0.1, w_bc=1.0, w_data=1.0, w_ic=0.0),
    )


def _reaction_diffusion_preset() -> ExperimentConfig:
    """Example 3: 1D reaction-diffusion, inverse problem (learns kappa)."""
    return ExperimentConfig(
        example="reaction_diffusion",
        problem={
            "true_params": {"D": 0.01, "kappa": 0.7},   # D stays fixed, kappa is learned
            "inverse_init": [0.1],                      # initial guess for kappa
            "domain_half_size": 2.0,                    # L
            "omega": 6.0,
        },
        data=DataConfig(n_colloc=10000, n_bc=10, n_ic=0, n_measu=100, n_val=512),  # n_measu: 50 and 100 were used originally
        model=ModelConfig(lib=("sin", "cos", "exp"),
                          hidden_units=6, edges_per_unit=3, num_blocks=4),
        loss_weights=LossWeights(w_pde=0.1, w_bc=1.0, w_data=1.0, w_ic=0.0),
    )


#: example name -> factory of its preset configuration
EXAMPLE_PRESETS = {
    "laplace": _laplace_preset,
    "van_der_pol": _van_der_pol_preset,
    "reaction_diffusion": _reaction_diffusion_preset,
}


def available_examples() -> List[str]:
    """Names of the examples that have a preset configuration."""
    return sorted(EXAMPLE_PRESETS)


def get_config(example: str = "laplace", **overrides: Any) -> ExperimentConfig:
    """
    Return the validated preset configuration of ``example`` with optional
    overrides (see ``ExperimentConfig.with_overrides``), e.g.::

        cfg = get_config("reaction_diffusion", seeds=[11, 22],
                         training={"epochs": 3000, "adam_epochs": 2800, "lbfgs_steps": 200})
    """
    name = str(example).lower()
    if name not in EXAMPLE_PRESETS:
        raise ConfigError(f"No preset for example '{example}'. Available presets: {available_examples()}. "
                          f"For a custom problem build an ExperimentConfig directly.")
    cfg = EXAMPLE_PRESETS[name]()
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg.validate()

