from pathlib import Path

import pytest

from phishfs.config import DEFAULTS, REPO_ROOT, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_match_spec():
    c = load_config(CONFIGS / "full.yaml")
    assert c["runs"] == 20 and c["pop_size"] == 20 and c["budget"] == 2000
    assert c["alpha"] == 0.99 and c["alpha_sweep"] == [0.9, 0.95, 0.999]
    assert c["sweep_methods"] == ["abhho", "bhho"] and c["fitness_subsample"] == 10000
    assert c["lgbm"] == {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1}
    assert c["classifiers"] == ["xgb", "dnn", "rf", "svm", "lr"] and c["svm_max_train"] == 20000
    assert len(c["datasets"]) == 6


def test_smoke_is_small():
    c = load_config(CONFIGS / "smoke.yaml")
    assert c["datasets"] == ["uci_phish", "tan2018"] and c["runs"] == 2 and c["budget"] == 100
    assert c["dnn"]["max_epochs"] == 5 and c["sweep_runs"] == 1


def test_unknown_key_rejected(tmp_path):
    (tmp_path / "x.yaml").write_text("bogus: 1\n")
    with pytest.raises(KeyError):
        load_config(tmp_path / "x.yaml")


def test_nested_dicts_merge_keywise():
    c = load_config(CONFIGS / "smoke.yaml")
    # smoke overrides only max_epochs; the other DNN keys come from DEFAULTS
    assert c["dnn"]["hidden"] == [256, 128, 64] and c["dnn"]["patience"] == 10
    assert c["lgbm"] == DEFAULTS["lgbm"]


def test_paths_resolved_and_defaults_not_mutated():
    c = load_config(CONFIGS / "smoke.yaml")
    assert c["data_dir"] == REPO_ROOT / "data"
    assert c["results_dir"] == "results_smoke"
    c["dnn"]["max_epochs"] = 999
    assert DEFAULTS["dnn"]["max_epochs"] == 100


def test_pilot_is_main_block_only():
    c = load_config(CONFIGS / "pilot.yaml")
    assert c["runs"] == 1 and c["sweep_runs"] == 0 and c["ablation_methods"] == []


def test_sanity_section():
    c = load_config(CONFIGS / "sanity.yaml")
    s = c["sanity"]
    assert s["functions"] == ["F1", "F5", "F9", "F10", "F11", "F12"]
    assert (s["dim"], s["pop"], s["iters"], s["runs"]) == (30, 30, 500, 30)
    assert c["runs"] == DEFAULTS["runs"]


def test_dev_config():
    c = load_config(CONFIGS / "dev.yaml")
    assert c["datasets"] == ["dev_spambase", "dev_ionosphere", "dev_musk"]
    assert c["runs"] == 10 and c["classifiers"] == ["xgb"] and c["results_dir"] == "results_dev"
    assert c["reference_method"] is None and c["ablation_methods"] == [] and c["sweep_runs"] == 0
    assert c["budget"] == 2000 and c["pop_size"] == 20 and c["alpha"] == 0.99
    grid = {f"{core}_{v}@r{r}_s{s}" for core in ("dbo", "so", "wo") for v in ("e", "e23")
            for r in ("0.10", "0.25") for s in ("0.10", "0.25")}
    assert len(grid) == 24 and set(c["main_methods"][:24]) == grid
    assert c["main_methods"][24:] == ["ga", "bhho", "bpso", "dbo_plain", "so_plain", "wo_plain"]
    assert len(c["main_methods"]) == 30 == len(set(c["main_methods"]))


CONFIRM_METHODS = [
    "ga", "ga_e@r0.25_s0.10", "bpso", "bpso_e23@r0.25_s0.10", "bgwo", "bgwo_e23@r0.25_s0.10",
    "dbo_plain", "dbo_e23@r0.25_s0.10", "so_plain", "so_e23@r0.25_s0.10", "wo_plain",
    "wo_e23@r0.25_s0.10", "mi", "l1lr", "all"]


def test_new_keys_default_to_inert_values():
    assert DEFAULTS["run_offset"] == 0 and DEFAULTS["enhancement_pairs"] == []
    for name in ("smoke", "pilot", "full", "dev"):
        c = load_config(CONFIGS / f"{name}.yaml")
        assert c["run_offset"] == 0 and c["enhancement_pairs"] == []


def test_confirm_config():
    c = load_config(CONFIGS / "confirm.yaml")
    assert c["main_methods"] == CONFIRM_METHODS
    assert c["classifiers"] == ["xgb", "rf", "lr"]
    assert c["runs"] == 10 and c["run_offset"] == 100
    assert c["reference_method"] is None and c["ablation_methods"] == [] and c["sweep_runs"] == 0
    assert c["results_dir"] == "results_confirm"
    assert c["budget"] == 2000 and c["pop_size"] == 20 and c["alpha"] == 0.99
    assert len(c["datasets"]) == 6
    assert c["enhancement_pairs"] == [
        ["ga", "ga_e@r0.25_s0.10"], ["bpso", "bpso_e23@r0.25_s0.10"],
        ["bgwo", "bgwo_e23@r0.25_s0.10"], ["dbo_plain", "dbo_e23@r0.25_s0.10"],
        ["so_plain", "so_e23@r0.25_s0.10"], ["wo_plain", "wo_e23@r0.25_s0.10"]]


def _cfg_file(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_enhancement_pairs_validated(tmp_path):
    ok = "main_methods: [ga, ga_e@r0.25_s0.10]\nreference_method: null\n"
    c = load_config(_cfg_file(tmp_path, ok + "enhancement_pairs: [[ga, ga_e@r0.25_s0.10]]\n"))
    assert c["enhancement_pairs"] == [["ga", "ga_e@r0.25_s0.10"]]
    bad = [
        "enhancement_pairs: [[ga, nosuch]]\n",  # an unknown id
        "enhancement_pairs: [[ga, ga_e@r0.25_s0.10], [ga, ga_e@r0.25_s0.10]]\n",  # duplicate
        "enhancement_pairs: [[ga]]\n",  # not a pair
        "enhancement_pairs: [ga]\n",  # not a list of pairs
        "enhancement_pairs: [[ga, ga_e@r0.25_s0.1]]\n",  # not canonical
    ]
    for extra in bad:
        with pytest.raises(ValueError):
            load_config(_cfg_file(tmp_path, ok + extra))
    # valid ids, but the enhanced one is not in main_methods
    with pytest.raises(ValueError, match="main_methods"):
        load_config(_cfg_file(tmp_path, "main_methods: [ga]\nreference_method: null\n"
                              "enhancement_pairs: [[ga, ga_e@r0.25_s0.10]]\n"))
    with pytest.raises(ValueError, match="main_methods"):
        load_config(_cfg_file(tmp_path, "main_methods: [ga_e@r0.25_s0.10]\nreference_method: null\n"
                              "enhancement_pairs: [[ga, ga_e@r0.25_s0.10]]\n"))


def test_run_offset_validated(tmp_path):
    for bad in ("-1", "1.5", "'a'", "true"):
        with pytest.raises(ValueError, match="run_offset"):
            load_config(_cfg_file(tmp_path, f"run_offset: {bad}\n"))
    assert load_config(_cfg_file(tmp_path, "run_offset: 7\n"))["run_offset"] == 7
