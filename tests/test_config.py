"""Configuration: defaults equal the original config.py values; validation; round trips."""

import json

import pytest

from symkan.config import (
    AdvancedConfig,
    ConfigError,
    ExperimentConfig,
    LossWeights,
    TrainingConfig,
    available_examples,
    get_config,
)

# ---- values of the original config.py (the authoritative reference) ----
ORIGINAL_TRAINING = dict(epochs=10800, adam_epochs=10500, lbfgs_steps=500, lbfgs_max_iter=15,
                         lr=5e-3, use_lbfgs=True, print_every=100, ckpt_every=400)
ORIGINAL_ADVANCED = dict(tau_start=4.0, tau_end=0.2, drop_tau_to=0.1, hard_gumbel=False,
                         sel_w_start=0.0, sel_w_end=5e-1, entropy_weight=0.9, nms_weight=0.9,
                         sel_start_frac=0.5, unit_gate_w=1e-4,
                         middle_lbfgs_harden=False, do_logit_snap=True, freeze_edges_for_lbfgs=True,
                         residual=True, train_proj_b=True, train_prim_beta=False, train_prim_bias=True,
                         train_readout_bias=False, use_unit_gates=False)
ORIGINAL_LOSS = dict(w_pde=0.1, w_bc=1.0, w_data=1.0, w_ic=0.0)
ORIGINAL_EXAMPLES = {
    "laplace": dict(
        problem={"in_dim": 2, "case": "poisson_sin_sin", "bc_noise_std": 0.01},
        data=dict(n_colloc=10000, n_bc=400, n_ic=0, n_measu=0, n_val=512),
        lib=("sin", "cos", "exp", "x", "x2", "const", "sinh", "cosh"),
    ),
    "van_der_pol": dict(
        problem={"true_params": {"a": 1.0, "mu": 0.01, "b": 2.15, "c": 1.0}, "inverse_init": [0.5, 0.05, 0.5],
                 "x0": 0.0, "y0": -1.0, "t_final": 50.0, "dt": 0.01},
        data=dict(n_colloc=10000, n_bc=0, n_ic=1, n_measu=100, n_val=512),
        lib=("sin", "cos", "exp", "x", "id"),
    ),
    "reaction_diffusion": dict(
        problem={"true_params": {"D": 0.01, "kappa": 0.7}, "inverse_init": [0.1], "domain_half_size": 2.0, "omega": 6.0},
        data=dict(n_colloc=10000, n_bc=10, n_ic=0, n_measu=100, n_val=512),
        lib=("sin", "cos", "exp"),
    ),
}


def test_available_examples():
    assert available_examples() == ["laplace", "reaction_diffusion", "van_der_pol"]


@pytest.mark.parametrize("name", sorted(ORIGINAL_EXAMPLES))
def test_presets_match_original_values(name):
    cfg = get_config(name)
    ref = ORIGINAL_EXAMPLES[name]
    assert cfg.example == name
    assert cfg.problem == ref["problem"]
    for k, v in ref["data"].items():
        assert getattr(cfg.data, k) == v, k
    assert cfg.model.lib == ref["lib"]
    assert (cfg.model.hidden_units, cfg.model.edges_per_unit, cfg.model.num_blocks) == (6, 3, 4)
    for k, v in ORIGINAL_LOSS.items():
        assert getattr(cfg.loss_weights, k) == v, k
    for k, v in ORIGINAL_TRAINING.items():
        assert getattr(cfg.training, k) == v, k
    for k, v in ORIGINAL_ADVANCED.items():
        assert getattr(cfg.advanced, k) == v, k
    assert cfg.results_dir == "results"
    assert cfg.seeds == (11,)
    assert cfg.training.device == "auto"


def test_section_defaults_match_original():
    assert {k: getattr(TrainingConfig(), k) for k in ORIGINAL_TRAINING} == ORIGINAL_TRAINING
    assert {k: getattr(AdvancedConfig(), k) for k in ORIGINAL_ADVANCED} == ORIGINAL_ADVANCED
    assert {k: getattr(LossWeights(), k) for k in ORIGINAL_LOSS} == ORIGINAL_LOSS


def test_overrides_merge_sections():
    cfg = get_config("laplace", seeds=[22, 33], results_dir="out",
                     training={"epochs": 200}, problem={"case": "laplace_sin_sinh"})
    assert cfg.seeds == (22, 33)
    assert cfg.results_dir == "out"
    assert cfg.training.epochs == 200
    assert cfg.training.adam_epochs == 10500  # untouched
    assert cfg.problem["case"] == "laplace_sin_sinh"
    assert cfg.problem["in_dim"] == 2          # untouched


def test_legacy_advanced_key_accepted():
    cfg = get_config("laplace", advanced={"Middle_LBFGS_harden": True})
    assert cfg.advanced.middle_lbfgs_harden is True


def test_round_trip_dict_and_json(tmp_path):
    cfg = get_config("van_der_pol", seeds=[1, 2])
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    path = tmp_path / "config.json"
    cfg.save_json(path)
    json.loads(path.read_text())  # valid JSON
    assert ExperimentConfig.load_json(path) == cfg


def test_unknown_example_name_rejected():
    with pytest.raises(ConfigError):
        ExperimentConfig(example="no_such_problem").validate()


@pytest.mark.parametrize("bad", [
    dict(seeds=[]),
    dict(seeds=["a"]),
    dict(data={"n_colloc": 0}),
    dict(data={"n_bc": -1}),
    dict(model={"lib": ()}),
    dict(model={"lib": ("sin", "not_a_primitive")}),
    dict(model={"hidden_units": 0}),
    dict(training={"epochs": 0}),
    dict(training={"lr": -1.0}),
    dict(training={"device": "no_such_device"}),
    dict(advanced={"sel_start_frac": 2.0}),
    dict(advanced={"tau_end": 0.0}),
    dict(loss_weights={"w_pde": -0.1}),
])
def test_validation_errors(bad):
    with pytest.raises(ConfigError):
        get_config("laplace", **bad)


def test_unknown_override_key_rejected():
    with pytest.raises(ConfigError):
        get_config("laplace", not_a_section=1)
    with pytest.raises(ConfigError):
        get_config("laplace", training={"not_a_field": 1})


def test_unknown_preset():
    with pytest.raises(ConfigError):
        get_config("heat")
