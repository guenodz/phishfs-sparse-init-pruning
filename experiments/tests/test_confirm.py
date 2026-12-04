"""Pre-registered confirmatory analysis (phase 3, spec 5-7): plain vs enhanced per optimizer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from phishfs import run as run_mod
from phishfs.analysis import confirm
from phishfs.analysis.__main__ import data_outputs, main
from phishfs.analysis.stats import holm
from phishfs.config import DEFAULTS, load_config
from phishfs.run import Job, config_hash

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAIRS = [["ga", "ga_e@r0.25_s0.10"], ["bpso", "bpso_e23@r0.25_s0.10"],
         ["bgwo", "bgwo_e23@r0.25_s0.10"], ["dbo_plain", "dbo_e23@r0.25_s0.10"],
         ["so_plain", "so_e23@r0.25_s0.10"], ["wo_plain", "wo_e23@r0.25_s0.10"]]
OPTS = ["ga", "bpso", "bgwo", "dbo", "so", "wo"]
DATASETS = ["phiusiil", "phiusiil_nosim", "uci_phish", "tan2018", "hannousse2021",
            "vrbancic2020"]
RUNS = list(range(101, 111))
P_ALL_POSITIVE = 2 / 1024  # exact two-sided Wilcoxon p, 10 pairs, every difference one sign


def _rows(ds, method, runs, n_sel, mcc):
    return [{"dataset": ds, "method": method, "alpha": 0.99, "run": r, "classifier": c,
             "n_selected": float(n), "mcc": float(m)}
            for r, n, m in zip(runs, n_sel, mcc) for c in ("xgb", "rf")]


def _df(cells, datasets=DATASETS, pairs=PAIRS, runs=RUNS):
    """cells: {(opt_index, dataset): "pass" | "tie" | "worse" | "skip_enh"}; default "pass".

    pass: enhanced has fewer features in every run, same MCC (H1 and H2 hold).
    tie: identical features and MCC (H1 fails, H2 holds). worse: fewer features, lower MCC in
    every run. skip_enh: no enhanced records.
    """
    R = len(runs)
    plain_n = 30 + np.arange(R)
    base_mcc = 0.9 + 0.001 * np.arange(R)
    rows = []
    for ds in datasets:
        for i, (plain, enh) in enumerate(pairs):
            kind = cells.get((i, ds), "pass")
            rows += _rows(ds, plain, runs, plain_n, base_mcc)
            if kind == "skip_enh":
                continue
            n_enh = plain_n if kind == "tie" else plain_n - 1 - np.arange(R)
            mcc_enh = base_mcc - (0.01 + 0.001 * np.arange(R) if kind == "worse" else 0)
            rows += _rows(ds, enh, runs, n_enh, mcc_enh)
    return pd.DataFrame(rows)


def _cell(paired, opt, ds, endpoint):
    sel = paired[(paired.optimizer == opt) & (paired.dataset == ds)
                 & (paired.endpoint == endpoint)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_confirm_handles_offset_runs():
    df = _df({})
    # shuffle row order and drop one enhanced run: pairing is by run index, not position
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    df = df[~((df.method == "ga_e@r0.25_s0.10") & (df.dataset == "tan2018") & (df.run == 105))]
    paired = confirm.paired_enhancement(df, PAIRS, DATASETS)
    assert len(paired) == len(OPTS) * len(DATASETS) * 2
    assert set(paired.endpoint) == {"mcc_xgb", "n_selected"}
    full = _cell(paired, "bpso", "tan2018", "n_selected")
    assert full.n == 10 and full.mean_plain == pytest.approx(34.5)
    assert full.mean_enh == pytest.approx(np.mean(30 + np.arange(10) - 1 - np.arange(10)))
    assert full.p == pytest.approx(P_ALL_POSITIVE) and full.direction == "fewer" and full.flag
    short = _cell(paired, "ga", "tan2018", "n_selected")
    assert short.n == 9 and short.flag
    assert short.mean_plain == pytest.approx(np.mean(np.delete(30 + np.arange(10), 4)))
    # fewer than R valid pairs: the cell is tested on what it has (not failed), but the
    # results are flagged incomplete and the cell is listed
    res = confirm.confirmatory_success(paired, DATASETS, runs=10)
    assert res["complete"] is False
    cell = res["optimizers"]["ga"]["per_dataset"]["tan2018"]
    assert cell["short"] is True and cell["h1"] and cell["h2"] and cell["success"]
    assert res["short_cells"] == [
        {"optimizer": "ga", "dataset": "tan2018", "endpoint": "mcc_xgb", "n": 9},
        {"optimizer": "ga", "dataset": "tan2018", "endpoint": "n_selected", "n": 9}]
    assert res["optimizers"]["bpso"]["per_dataset"]["tan2018"]["short"] is False
    assert "fewer than 10" in confirm.success_table(res)
    full = confirm.confirmatory_success(
        confirm.paired_enhancement(_df({}), PAIRS, DATASETS), DATASETS, runs=10)
    assert full["complete"] is True and full["short_cells"] == []


def test_guards_duplicate_optimizer_and_run():
    with pytest.raises(ValueError, match="optimizer"):
        confirm.paired_enhancement(_df({}), PAIRS + [["ga", "ga_e@r0.10_s0.10"]], DATASETS)
    df = _df({})
    dup = df[(df.method == "bpso") & (df.dataset == "tan2018") & (df.run == 101)]
    with pytest.raises(ValueError, match="run"):
        confirm.paired_enhancement(pd.concat([df, dup]), PAIRS, DATASETS)


def test_h1_h2_flags_and_holm_family_size_6():
    df = _df({(1, "uci_phish"): "tie", (2, "uci_phish"): "worse"})
    paired = confirm.paired_enhancement(df, PAIRS, DATASETS)
    for endpoint in ("n_selected", "mcc_xgb"):
        fam = paired[(paired.dataset == "uci_phish") & (paired.endpoint == endpoint)]
        assert list(fam.optimizer) == OPTS
        np.testing.assert_allclose(fam.p_holm.to_numpy(), holm(fam.p.to_numpy()))
    ga = _cell(paired, "ga", "uci_phish", "n_selected")
    # five equal smallest p-values: Holm multiplies the first by m = 6
    assert ga.p_holm == pytest.approx(6 * P_ALL_POSITIVE) and ga.flag
    assert not _cell(paired, "bpso", "uci_phish", "n_selected").flag  # tie: H1 fails
    assert _cell(paired, "bpso", "uci_phish", "mcc_xgb").flag  # ... H2 holds
    worse = _cell(paired, "bgwo", "uci_phish", "mcc_xgb")
    assert worse.direction == "worse" and worse.p_holm < 0.05 and not worse.flag  # H2 fails
    assert _cell(paired, "bgwo", "uci_phish", "n_selected").flag
    assert _cell(paired, "ga", "uci_phish", "mcc_xgb").flag
    assert _cell(paired, "ga", "uci_phish", "mcc_xgb").direction == "tie"
    assert _cell(paired, "dbo", "uci_phish", "n_selected").plain == "dbo_plain"
    assert _cell(paired, "dbo", "uci_phish", "n_selected").enhanced == "dbo_e23@r0.25_s0.10"


def test_missing_pair_member_fails_cell():
    df = _df({(5, "tan2018"): "skip_enh"})
    # zero valid MCC pairs for so on hannousse2021 (plain MCC all NaN)
    df.loc[(df.method == "so_plain") & (df.dataset == "hannousse2021"), "mcc"] = np.nan
    paired = confirm.paired_enhancement(df, PAIRS, DATASETS)
    for endpoint in ("n_selected", "mcc_xgb"):
        c = _cell(paired, "wo", "tan2018", endpoint)
        assert c.n == 0 and np.isnan(c.p) and np.isnan(c.p_holm) and not c.flag
        assert c.direction == "missing"
        ga = _cell(paired, "ga", "tan2018", endpoint)
        if endpoint == "n_selected":  # NaN excluded from Holm m: 5 tests left
            assert ga.p_holm == pytest.approx(5 * P_ALL_POSITIVE)
    so_mcc = _cell(paired, "so", "hannousse2021", "mcc_xgb")
    so_feat = _cell(paired, "so", "hannousse2021", "n_selected")
    assert so_mcc.n == 0 and np.isnan(so_mcc.p) and not so_mcc.flag
    assert so_feat.n == 10 and so_feat.p_holm < 0.05 and not so_feat.flag  # both flags fail
    # a configured dataset with no records at all: every cell there is missing
    paired = confirm.paired_enhancement(df[df.dataset != "vrbancic2020"], PAIRS, DATASETS)
    v = paired[paired.dataset == "vrbancic2020"]
    assert len(v) == 12 and not v.flag.any() and (v.n == 0).all()
    res = confirm.confirmatory_success(paired, DATASETS)
    assert res["complete"] is False and res["datasets_missing"] == ["vrbancic2020"]
    assert res["optimizers"]["wo"]["per_dataset"]["tan2018"]["success"] is False
    assert res["optimizers"]["wo"]["per_dataset"]["tan2018"]["missing"] is True
    assert {"optimizer": "wo", "dataset": "tan2018"} in res["missing_cells"]
    assert res["optimizers"]["ga"]["per_dataset"]["vrbancic2020"]["success"] is False
    # 6 configured, 5 observed: ga passes on 5 (still >= 4); wo on 4 (tan2018 missing)
    assert res["optimizers"]["ga"]["n_datasets_succeeding"] == 5
    assert res["optimizers"]["wo"]["n_datasets_succeeding"] == 4
    assert res["optimizers"]["so"]["n_datasets_succeeding"] == 4


def test_all_zero_differences():
    cells = {(i, ds): "tie" for i in range(6) for ds in DATASETS}
    paired = confirm.paired_enhancement(_df(cells), PAIRS, DATASETS)
    assert (paired.p == 1.0).all() and (paired.p_holm == 1.0).all()
    assert (paired.direction == "tie").all()
    assert not paired[paired.endpoint == "n_selected"].flag.any()  # H1 False
    assert paired[paired.endpoint == "mcc_xgb"].flag.all()  # H2 True
    res = confirm.confirmatory_success(paired, DATASETS)
    assert res["n_optimizers_succeeding"] == 0 and res["headline"] is False
    assert res["complete"] is True


def _fail_on(opt_index, datasets):
    return {(opt_index, ds): "tie" for ds in datasets}


def test_success_thresholds():
    # ga passes on 4 of 6, bpso on 3 of 6 (fails), the other four pass everywhere -> 5 of 6
    cells = {**_fail_on(0, DATASETS[:2]), **_fail_on(1, DATASETS[:3])}
    res = confirm.confirmatory_success(
        confirm.paired_enhancement(_df(cells), PAIRS, DATASETS), DATASETS)
    assert res["optimizers"]["ga"]["n_datasets_succeeding"] == 4
    assert res["optimizers"]["ga"]["success"] is True
    assert res["optimizers"]["bpso"]["n_datasets_succeeding"] == 3
    assert res["optimizers"]["bpso"]["success"] is False
    assert res["n_optimizers_succeeding"] == 5 and res["headline"] is True
    assert res["complete"] is True and res["datasets_missing"] == []
    assert res["min_datasets"] == 4 and res["min_optimizers"] == 5
    assert "at least 4 of the 6 datasets" in res["rule"]
    assert "at least 5 of the 6 optimizers" in res["rule"]
    assert res["optimizers"]["ga"]["label"] == "GA"
    assert res["optimizers"]["dbo"]["label"] == "BDBO"
    d = res["optimizers"]["bpso"]["per_dataset"]["phiusiil"]
    assert d["h1"] is False and d["h2"] is True and d["success"] is False
    assert d["n_selected"]["p"] == 1.0 and d["mcc_xgb"]["n"] == 10
    json.dumps(res)  # JSON-safe
    # a fourth failing optimizer (wo on 3 of 6): 4 of 6 -> headline False
    cells.update(_fail_on(5, DATASETS[3:]))
    res = confirm.confirmatory_success(
        confirm.paired_enhancement(_df(cells), PAIRS, DATASETS), DATASETS)
    assert res["n_optimizers_succeeding"] == 4 and res["headline"] is False
    tex = confirm.success_table(res)
    assert "at least 5 of the 6 optimizers" in tex and "Headline" in tex


def test_shap_method_config(tmp_path):
    assert DEFAULTS["shap_method"] is None
    c = load_config(CONFIGS / "confirm.yaml")
    assert c["shap_method"] == "ga_e@r0.25_s0.10"
    assert config_hash(dict(c, shap_method=None)) == config_hash(c)  # not result-relevant
    ok = "main_methods: [ga, ga_e@r0.25_s0.10]\nreference_method: null\n"
    for bad in ("shap_method: nosuch\n", "shap_method: bpso\n"):
        p = tmp_path / "c.yaml"
        p.write_text(ok + bad)
        with pytest.raises(ValueError, match="shap_method"):
            load_config(p)


def test_enhanced_ranks_and_shap_method(tmp_path, monkeypatch):
    df = _df({(1, "uci_phish"): "tie"}, datasets=DATASETS[:3])
    tex = confirm.enhanced_ranks_table(df, PAIRS)
    # only the configured datasets are ranked
    assert "$N=3$" in tex
    assert "$N=2$" in confirm.enhanced_ranks_table(df, PAIRS, datasets=DATASETS[1:3])
    for _, enh in PAIRS:
        from phishfs.analysis.common import method_label
        assert method_label(enh, tex=True) in tex
    assert "Friedman" in tex and "descriptive" in tex.lower()
    for plain, _ in PAIRS:  # only the enhanced ids are ranked
        from phishfs.analysis.common import method_label
        assert f"{method_label(plain, tex=True)} &" not in tex

    # SHAP with reference_method null takes its >= 50% subset from shap_method's masks
    from phishfs.analysis import __main__ as amain
    from phishfs.analysis import shap_analysis
    root = tmp_path / "res"
    feats = ["a", "b", "c"]
    for r in (101, 102):
        for m, mask in (("ga", [1, 1, 1]), ("ga_e@r0.25_s0.10", [1, 0, 0])):
            _write(root, _record("uci_phish", m, r, mask, feats, 0.9, ["xgb"]))
    calls = []
    monkeypatch.setattr(amain, "data_available", lambda ds, d: True)
    monkeypatch.setattr(shap_analysis, "run_shap",
                        lambda ds, masks, names, cfg, t, f, name: calls.append(
                            (ds, masks.tolist(), name)))
    cfg = dict(load_config(CONFIGS / "confirm.yaml"), datasets=["uci_phish"])
    main_df = amain.load_runs(root, "main")
    data_outputs(root, cfg, main_df, tmp_path, tmp_path)
    assert calls == [("uci_phish", [[True, False, False]] * 2, "GA-E (ρ=0.25, s=0.10)")]
    calls.clear()
    data_outputs(root, dict(cfg, shap_method=None), main_df, tmp_path, tmp_path)
    assert calls == []


# --- CLI ----------------------------------------------------------------------------------

def _record(ds, method, run, mask, feats, mcc, clfs):
    metrics = {k: float(mcc) for k in ("acc", "precision", "recall", "f1", "mcc", "auc")}
    metrics.update(fpr=0.01, fnr=0.01, train_time_s=0.1, infer_ms_per_1k=0.1)
    n = int(sum(mask))
    return {"dataset": ds, "method": method, "run": run, "block": "main", "alpha": 0.99,
            "seed_split": 1, "seed_opt": 2, "test_idx_hash": f"h{run}", "n_nan_imputed": 0,
            "n_features_total": len(feats), "mask": list(mask), "feature_names": feats,
            "n_selected": n, "fitness": 0.1, "err": 0.05, "n_evals": 100, "fs_time_s": 1.0,
            "history": [[20, 0.2], [100, 0.1]], "improvements": [[1, 0.3], [42, 0.1]],
            "downstream": {c: dict(metrics) for c in clfs}, "config_hash": "c",
            "git_hash": "g", "git_dirty": False}


def _write(root, rec):
    job = Job(rec["dataset"], rec["method"], rec["run"], rec["block"], rec["alpha"])
    path = run_mod.result_path(root, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def write_confirm_results(root, datasets, runs, clfs=("xgb", "rf", "lr")):
    """Every confirm.yaml method on ``datasets`` x ``runs``: enhanced ids select fewer."""
    feats = [f"f{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    cfg = load_config(CONFIGS / "confirm.yaml")
    enhanced = {e for _, e in cfg["enhancement_pairs"]}
    for ds in datasets:
        for r in runs:
            for m in cfg["main_methods"]:
                n = 40 if m == "all" else int(rng.integers(5, 12) if m in enhanced
                                              else rng.integers(15, 30))
                mask = [1] * n + [0] * (40 - n)
                _write(root, _record(ds, m, r, mask, feats, 0.9 + 0.05 * rng.random(), clfs))
    return cfg


def test_cli_writes_confirm_outputs(tmp_path, capsys):
    root = tmp_path / "results_confirm"
    write_confirm_results(root, DATASETS[2:4], [101, 102, 103])
    raw = yaml.safe_load((CONFIGS / "confirm.yaml").read_text())
    raw.update(data_dir=str(tmp_path / "no_data"))
    cfg_path = tmp_path / "confirm.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    assert main(["--results", str(root), "--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    t, f = root / "tables", root / "figures"
    for name in ("paired_enhancement.tex", "paired_enhancement.json",
                 "confirmatory_success.tex", "confirmatory_success.json",
                 "enhanced_ranks.tex"):
        assert (t / name).is_file(), name
    assert (f / "feature_reduction.pdf").is_file()
    res = json.loads((t / "confirmatory_success.json").read_text())
    assert res["datasets"] == DATASETS
    assert res["complete"] is False  # 4 configured datasets have no records
    assert sorted(res["datasets_missing"]) == sorted(DATASETS[:2] + DATASETS[4:])
    assert res["headline"] is False  # 3 runs: Wilcoxon p >= 0.25, H1 can never hold
    assert list(res["optimizers"]) == OPTS
    stex = (t / "confirmatory_success.tex").read_text()
    assert res["rule"].startswith("Pre-registered confirmatory rule")
    assert "Pre-registered confirmatory rule" in stex and "at least 5 of the 6 optimizers" in stex
    paired = json.loads((t / "paired_enhancement.json").read_text())
    assert len(paired) == 6 * 6 * 2
    note = (root / "exploratory_note.md").read_text()
    for needle in ("results_main1", "158", "900", "never used before", "101", "110",
                   "results_dev1", "not", "blind", "Vrban", "over-prun", "tag confirmatory-start",
                   "required by the pre-registered design (spec §7)"):
        assert needle in note, needle
    assert "confirmatory verdict" in out.lower() and "NOT MET" in out
    # 3 runs written, confirm.yaml has runs: 10 -> every present cell is short
    assert res["runs"] == 10 and len(res["short_cells"]) == 6 * 2 * 2
    assert "fewer than 10 valid run pairs" in out

    # a config without enhancement_pairs writes none of these
    other = tmp_path / "other"
    write_confirm_results(other, DATASETS[2:3], [1, 2], clfs=("xgb",))
    raw.update(enhancement_pairs=[], shap_method=None)
    cfg_path.write_text(yaml.safe_dump(raw))
    assert main(["--results", str(other), "--config", str(cfg_path)]) == 0
    assert not (other / "exploratory_note.md").exists()
    for name in ("paired_enhancement.json", "confirmatory_success.json", "enhanced_ranks.tex"):
        assert not (other / "tables" / name).exists()
    assert not (other / "figures" / "feature_reduction.pdf").exists()
