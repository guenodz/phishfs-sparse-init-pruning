"""Experiment configuration: DEFAULTS, YAML loading, key validation."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from phishfs.methods import is_canonical, parse_method

# src/phishfs/config.py -> parents: phishfs, src, experiments, <repo root>
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXPERIMENTS_DIR.parent

DEFAULTS: dict = {
    "datasets": ["phiusiil", "phiusiil_nosim", "uci_phish", "tan2018", "hannousse2021", "vrbancic2020"],
    "runs": 20,
    # Run indices are run_offset+1 .. run_offset+runs. The confirmatory study uses 100 so its
    # splits and seeds (stable_seed of the run index) never reuse an earlier study's.
    "run_offset": 0,
    "pop_size": 20,
    "budget": 2000,  # fitness evaluations per optimizer run
    "alpha": 0.99,
    "alpha_sweep": [0.9, 0.95, 0.999],
    "main_methods": ["abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr",
                     "all"],
    # The method every other main method is compared with (Wilcoxon, markers, SHAP); null =
    # no reference (the analysis then writes descriptive outputs only). Must be in main_methods.
    "reference_method": "abhho",
    # [[plain_id, enhanced_id], ...]: the paired comparisons of the confirmatory analysis.
    # Both ids must be in main_methods; like main_methods, it does not change any job's result.
    "enhancement_pairs": [],
    # With reference_method null, the method whose >= 50 % feature subset SHAP explains (null =
    # no SHAP). Must be in main_methods; analysis-only, so it is not part of config_hash.
    "shap_method": None,
    "sweep_methods": ["abhho", "bhho"],
    "sweep_runs": 20,
    "ablation_methods": ["bhho_xi"],
    "fitness_subsample": 10000,
    "lgbm": {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1},
    "classifiers": ["xgb", "dnn", "rf", "svm", "lr"],
    "dnn": {
        "hidden": [256, 128, 64],
        "dropout": 0.3,
        "lr": 0.001,
        "batch_size": 512,
        "max_epochs": 100,
        "patience": 10,
        "val_frac": 0.1,
    },
    "svm_max_train": 20000,
    "workers": 10,
    "data_dir": "../data",  # relative to experiments/; resolved to REPO_ROOT/"data"
    "results_dir": "results",  # relative to experiments/; left as given
}

# Keys that may appear in a config file but are not experiment settings.
# `sanity` holds the optimizer sanity-check parameters (functions, dim, pop,
# iters, runs) used only by sanity.yaml.
EXTRA_KEYS = {"sanity"}

# Nested dicts that merge key-wise over their defaults instead of replacing them.
_NESTED = ("lgbm", "dnn")


def validate_methods(cfg: dict) -> None:
    """ValueError unless every method id is canonical and the reference is a main method."""
    for key in ("main_methods", "sweep_methods", "ablation_methods"):
        for mid in cfg[key]:
            parse_method(mid)  # ValueError if invalid
            if not is_canonical(mid):
                raise ValueError(f"{key}: {mid!r} is not canonical (use two decimals, "
                                 "e.g. so_e@r0.10_s0.25)")
    offset = cfg["run_offset"]
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"run_offset must be an integer >= 0, got {offset!r}")
    pairs = cfg["enhancement_pairs"]
    if not isinstance(pairs, list):
        raise ValueError("enhancement_pairs must be a list of [plain, enhanced] pairs")
    seen = set()
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"enhancement_pairs: {pair!r} is not a [plain, enhanced] pair")
        for mid in pair:
            parse_method(mid)  # ValueError if invalid
            if not is_canonical(mid):
                raise ValueError(f"enhancement_pairs: {mid!r} is not canonical (use two "
                                 "decimals, e.g. so_e@r0.10_s0.25)")
            if mid not in cfg["main_methods"]:
                raise ValueError(f"enhancement_pairs: {mid!r} is not in main_methods")
        if tuple(pair) in seen:
            raise ValueError(f"enhancement_pairs: duplicate pair {list(pair)!r}")
        seen.add(tuple(pair))
    shap_method = cfg["shap_method"]
    if shap_method is not None:
        try:
            parse_method(shap_method)
        except (ValueError, TypeError) as e:
            raise ValueError(f"shap_method {shap_method!r} is not a valid method id") from e
        if shap_method not in cfg["main_methods"]:
            raise ValueError(f"shap_method {shap_method!r} is not in main_methods")
    ref = cfg["reference_method"]
    if ref is not None:
        parse_method(ref)
        if ref not in cfg["main_methods"]:
            raise ValueError(f"reference_method {ref!r} is not in main_methods")


def default_config() -> dict:
    """DEFAULTS as a deep copy with data_dir resolved (what an empty config file gives)."""
    cfg = copy.deepcopy(DEFAULTS)
    cfg["data_dir"] = (EXPERIMENTS_DIR / cfg["data_dir"]).resolve()
    return cfg


def load_config(path: str | Path) -> dict:
    """Load a YAML config, merge it over DEFAULTS and validate the keys.

    Raises KeyError on unknown top-level keys or unknown keys inside lgbm/dnn, and ValueError
    on an invalid method id, a reference_method, shap_method or enhancement_pairs id not in
    main_methods, a duplicate pair, or an invalid run_offset.
    DEFAULTS is never mutated; the returned dict is a deep copy.
    """
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    if not isinstance(user, dict):
        raise ValueError(f"{path}: top level must be a mapping")

    unknown = set(user) - set(DEFAULTS) - EXTRA_KEYS
    if unknown:
        raise KeyError(f"unknown config keys in {path}: {sorted(unknown)}")

    cfg = copy.deepcopy(DEFAULTS)
    for key, value in user.items():
        if key in _NESTED:
            bad = set(value) - set(DEFAULTS[key])
            if bad:
                raise KeyError(f"unknown {key} keys in {path}: {sorted(bad)}")
            cfg[key].update(copy.deepcopy(value))
        else:
            cfg[key] = copy.deepcopy(value)

    validate_methods(cfg)
    cfg["data_dir"] = (EXPERIMENTS_DIR / cfg["data_dir"]).resolve()
    return cfg
