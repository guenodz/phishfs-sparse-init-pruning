"""The pre-registered development selection rule (spec 6, rule_version 2), on synthetic results."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phishfs import dev_select
from phishfs.config import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml")
DATASETS = CFG["datasets"]
GRID = [m for m in CFG["main_methods"] if "@" in m]
BASELINES = [m for m in CFG["main_methods"] if "@" not in m]
RUNS = range(1, CFG["runs"] + 1)
BASE = {r: 0.90 + 0.01 * (r % 3) for r in RUNS}


_WILCOXON_CACHE = {}


@pytest.fixture(autouse=True)
def memoized_wilcoxon(monkeypatch):
    """scipy's exact test with ties is slow (~50 ms) and the synthetic frames repeat the same
    paired samples hundreds of times; memoize the real function on its inputs (same results)."""
    real = dev_select.wilcoxon_paired

    def cached(x, y):
        key = (np.asarray(x, float).tobytes(), np.asarray(y, float).tobytes())
        if key not in _WILCOXON_CACHE:
            _WILCOXON_CACHE[key] = real(x, y)
        return _WILCOXON_CACHE[key]

    monkeypatch.setattr(dev_select, "wilcoxon_paired", cached)


def wiggle(r):  # paired noise with zero mean over the 10 runs and a sign-balanced signed-rank
    return 0.02 if r % 2 else -0.02


def build(mcc=None, nsel=None, drop=()):
    """Long frame (one xgb row per run). mcc/nsel: {(method, ds): callable(run) or {run: v}}."""
    mcc, nsel = mcc or {}, nsel or {}
    rows = []
    for ds in DATASETS:
        for i, m in enumerate(CFG["main_methods"]):
            for r in RUNS:
                if (m, ds, r) in drop or (m, ds) in drop:
                    continue
                if m == "ga":
                    v = BASE[r]
                elif m in BASELINES:
                    v = BASE[r] - 0.05  # clearly worse baselines; ga (first) is the best one
                else:
                    v = BASE[r] + wiggle(r)
                f = mcc.get((m, ds)) or mcc.get((m, None))
                if f is not None:
                    v = f(r) if callable(f) else f[r]
                g = nsel.get((m, ds)) or nsel.get((m, None))
                n = (g(r) if callable(g) else g[r]) if g is not None else 20.0 + i
                rows.append({"dataset": ds, "method": m, "alpha": CFG["alpha"], "run": r,
                             "classifier": "xgb", "mcc": v, "n_selected": n})
    return pd.DataFrame(rows)


def shift(delta):
    """MCC = ga's mcc + delta + sign-balanced noise (mean difference to the best baseline = delta)."""
    return lambda r: BASE[r] + delta + wiggle(r)


def only_eligible(*keep):
    """Every grid configuration not in ``keep`` is clearly worse than the best baseline."""
    return {(m, None): shift(-0.2) for m in GRID if m not in keep}


def row(res, method, ds):
    return next(t for t in res["table"] if t["method"] == method and t["dataset"] == ds)


def test_selection_margin():
    a, b = "dbo_e@r0.10_s0.10", "so_e@r0.10_s0.10"
    res = dev_select.select(build(mcc={(a, None): shift(-0.004), (b, None): shift(-0.006)}), CFG)
    for ds in DATASETS:
        ra, rb = row(res, a, ds), row(res, b, ds)
        assert ra["best_baseline"] == "ga" and ra["best_baseline_mcc"] == pytest.approx(
            np.mean(list(BASE.values())))
        assert ra["mean_mcc"] == pytest.approx(ra["best_baseline_mcc"] - 0.004)
        assert ra["p"] > 0.05 and ra["eligible"] is True  # "worse" by sign, but not significantly
        assert rb["p"] > 0.05 and rb["eligible"] is False  # fails on the margin alone


def test_selection_wilcoxon_loss():
    a = "dbo_e@r0.10_s0.10"
    loss = lambda r: BASE[r] - 0.001 - 0.0002 * r  # mean diff -0.0021 (inside the margin), always worse
    gain = lambda r: BASE[r] + 0.01 + 0.0002 * r  # significantly better: not a loss
    res = dev_select.select(build(mcc={(a, None): loss, ("so_e@r0.10_s0.10", None): gain}), CFG)
    r = row(res, a, DATASETS[0])
    assert r["mean_mcc"] > r["best_baseline_mcc"] - 0.005
    assert r["p"] < 0.05 and r["worse"] is True and r["eligible"] is False
    g = row(res, "so_e@r0.10_s0.10", DATASETS[0])
    assert g["p"] < 0.05 and g["worse"] is False and g["eligible"] is True


def test_selection_loss_on_one_dataset_is_ineligible_overall():
    a = "dbo_e23@r0.10_s0.10"
    loss = lambda r: BASE[r] - 0.001 - 0.0002 * r
    res = dev_select.select(build(mcc={(a, DATASETS[1]): loss}, nsel={(a, None): lambda r: 1.0}), CFG)
    assert [row(res, a, d)["eligible"] for d in DATASETS] == [True, False, True]
    assert res["chosen"]["method"] != a and a not in res["scores"]
    assert row(res, a, DATASETS[0])["rank"] is None  # only overall-eligible configs are ranked


@pytest.mark.parametrize("keep, want", [
    # smaller s first
    (("so_e@r0.10_s0.25", "wo_e@r0.25_s0.10"), "wo_e@r0.25_s0.10"),
    # same s: smaller rho
    (("so_e@r0.25_s0.10", "wo_e@r0.10_s0.10"), "wo_e@r0.10_s0.10"),
    # same s and rho: _e23 before _e
    (("dbo_e@r0.10_s0.10", "so_e23@r0.10_s0.10"), "so_e23@r0.10_s0.10"),
    # same everything but the core: alphabetical
    (("wo_e23@r0.10_s0.10", "so_e23@r0.10_s0.10", "dbo_e23@r0.10_s0.10"), "dbo_e23@r0.10_s0.10"),
    (("wo_e@r0.25_s0.25", "so_e@r0.25_s0.25"), "so_e@r0.25_s0.25"),
])
def test_selection_rank_and_ties(keep, want):
    # identical n_selected everywhere, so every eligible score ties and only the tie-break decides
    res = dev_select.select(build(mcc=only_eligible(*keep), nsel={(m, None): lambda r: 15.0 for m in GRID}), CFG)
    assert res["chosen"]["method"] == want
    assert set(res["scores"]) == set(keep) and len(set(res["scores"].values())) == 1


def test_selection_all_tied_full_order():
    res = dev_select.select(build(nsel={(m, None): lambda r: 15.0 for m in GRID}), CFG)
    assert res["chosen"] == {"method": "dbo_e23@r0.10_s0.10", "core": "dbo", "variant": "e23",
                             "rho": 0.10, "s": 0.10}
    assert res["rule_version"] == 2 and len(res["scores"]) == 24


def test_selection_mean_rank_over_datasets():
    a, b, c = "dbo_e@r0.10_s0.10", "so_e@r0.10_s0.10", "wo_e@r0.10_s0.10"
    n = lambda *per_ds: {(m, ds): (lambda v: (lambda r: v))(v) for (m, v_by_ds) in per_ds
                         for ds, v in zip(DATASETS, v_by_ds)}
    # n_selected per dataset (a, b, c): a ranks 1,3,3  b 2,1,1  c 3,2,2 -> scores 7/3, 4/3, 7/3
    nsel = n((a, (5, 9, 9)), (b, (6, 3, 3)), (c, (7, 4, 4)))
    res = dev_select.select(build(mcc=only_eligible(a, b, c), nsel=nsel), CFG)
    assert res["chosen"]["method"] == b
    assert res["scores"] == {a: pytest.approx(7 / 3), b: pytest.approx(4 / 3), c: pytest.approx(7 / 3)}
    assert row(res, a, DATASETS[1])["rank"] == 3 and row(res, b, DATASETS[1])["rank"] == 1
    assert row(res, b, DATASETS[0])["mean_n_selected"] == 6


def test_selection_average_ranks_for_ties_and_ineligible_ignored():
    a, b, c = "dbo_e@r0.10_s0.10", "so_e@r0.10_s0.10", "wo_e@r0.10_s0.10"
    nsel = {(a, None): lambda r: 5.0, (b, None): lambda r: 5.0, (c, None): lambda r: 9.0,
            # fewest features of all, but ineligible: must not take rank 1
            ("dbo_e@r0.25_s0.25", None): lambda r: 1.0}
    res = dev_select.select(build(mcc=only_eligible(a, b, c), nsel=nsel), CFG)
    assert row(res, a, DATASETS[0])["rank"] == 1.5 and row(res, b, DATASETS[0])["rank"] == 1.5
    assert row(res, c, DATASETS[0])["rank"] == 3 and res["chosen"]["method"] == a


def test_selection_best_baseline_tie_goes_to_first_in_config_order():
    mcc = {(m, None): (lambda r: BASE[r]) for m in BASELINES}  # all six baselines identical
    res = dev_select.select(build(mcc=mcc), CFG)
    assert row(res, GRID[0], DATASETS[0])["best_baseline"] == "ga"


def test_selection_best_baseline_is_per_dataset():
    mcc = {("bpso", DATASETS[2]): lambda r: BASE[r] + 0.03}
    res = dev_select.select(build(mcc=mcc), CFG)
    assert row(res, GRID[0], DATASETS[0])["best_baseline"] == "ga"
    assert row(res, GRID[0], DATASETS[2])["best_baseline"] == "bpso"
    assert row(res, GRID[0], DATASETS[2])["eligible"] is False  # 0.03 below the new best


def test_selection_none_eligible_chosen_null():
    res = dev_select.select(build(mcc=only_eligible()), CFG)
    assert res["chosen"] is None and res["scores"] == {}
    assert not any(t["eligible"] for t in res["table"])


def test_selection_handles_nan_and_missing_runs():
    a = "dbo_e@r0.10_s0.10"
    # a NaN MCC in one run: the mean skips it and the Wilcoxon pair is dropped
    v = {r: BASE[r] - 0.002 + wiggle(r) for r in RUNS}
    v[3] = float("nan")
    res = dev_select.select(build(mcc={(a, None): v}), CFG)
    r = row(res, a, DATASETS[0])
    assert math.isfinite(r["mean_mcc"]) and math.isfinite(r["p"]) and r["eligible"] is True
    # an all-NaN configuration is ineligible, not a crash
    res = dev_select.select(build(mcc={(a, None): lambda r: float("nan")}), CFG)
    assert row(res, a, DATASETS[0])["eligible"] is False and res["chosen"]["method"] != a
    # a missing run is refused, never skipped
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(build(drop={(a, DATASETS[0], 4)}), CFG)


@pytest.mark.parametrize("drop", [
    {("so_e@r0.25_s0.25", "dev_musk")},  # a grid configuration missing on one dataset
    {("bpso", "dev_ionosphere")},  # a baseline missing on one dataset
    {("wo_plain", "dev_spambase", 10)},  # fewer than `runs` runs
    {("ga", "dev_musk")},
])
def test_selection_refuses_incomplete_results(drop):
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(build(drop=drop), CFG)


def test_selection_refuses_wrong_alpha_or_classifier_only_data():
    df = build()
    df["classifier"] = "rf"
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(df, CFG)


# --- CLI over record files ----------------------------------------------------------------

def write_records(df, results, edit=None):
    """One record file per row; edit(record dict) may change provenance fields in place."""
    for rec in df.itertuples():
        d = Path(results) / "raw" / "main" / rec.dataset / rec.method / f"a{rec.alpha!r}"
        d.mkdir(parents=True, exist_ok=True)
        metrics = {k: 0.0 for k in ["acc", "precision", "recall", "f1", "mcc", "auc", "fpr", "fnr",
                                    "train_time_s", "infer_ms_per_1k"]}
        metrics["mcc"] = rec.mcc
        out = {"dataset": rec.dataset, "method": rec.method, "alpha": rec.alpha, "run": rec.run,
               "n_selected": rec.n_selected, "fitness": 0.1, "err": 0.1, "fs_time_s": 1.0,
               "downstream": {"xgb": metrics}, "test_idx_hash": f"h{rec.dataset}{rec.run}",
               "git_hash": "g", "config_hash": "c", "git_dirty": False}
        if edit is not None:
            edit(out)
        (d / f"run_{rec.run:02d}.json").write_text(json.dumps(out))


def test_cli_writes_selection_json(tmp_path, capsys):
    write_records(build(nsel={(m, None): lambda r: 15.0 for m in GRID}), tmp_path / "res")
    rc = dev_select.main(["--results", str(tmp_path / "res"), "--config",
                          str(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml")])
    assert rc == 0
    out = json.loads((tmp_path / "res" / "selection.json").read_text())
    assert out["rule_version"] == 2 and out["chosen"]["method"] == "dbo_e23@r0.10_s0.10"
    assert set(out["chosen"]) == {"method", "core", "variant", "rho", "s"}
    assert len(out["table"]) == 24 * 3
    assert set(out["table"][0]) >= {"method", "dataset", "mean_mcc", "best_baseline",
                                    "best_baseline_mcc", "p", "worse", "eligible",
                                    "mean_n_selected", "rank"}
    assert "dbo_e23@r0.10_s0.10" in capsys.readouterr().out
    assert out["provenance_summary"] == [{"git_hash": "g", "config_hash": "c",
                                          "git_dirty": False, "n": 30 * 3 * 10}]


def test_cli_exit_3_when_none_eligible(tmp_path):
    write_records(build(mcc=only_eligible()), tmp_path / "res")
    out = tmp_path / "sel.json"
    rc = dev_select.main(["--results", str(tmp_path / "res"), "--config",
                          str(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml"),
                          "--out", str(out)])
    assert rc == 3 and json.loads(out.read_text())["chosen"] is None


def test_cli_exit_2_on_incomplete_and_writes_nothing(tmp_path):
    write_records(build(drop={("so_e@r0.25_s0.25", "dev_musk", 7)}), tmp_path / "res")
    rc = dev_select.main(["--results", str(tmp_path / "res"), "--config",
                          str(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml")])
    assert rc == 2 and not (tmp_path / "res" / "selection.json").exists()


def test_cli_exit_2_on_empty_results(tmp_path):
    rc = dev_select.main(["--results", str(tmp_path / "nothing"), "--config",
                          str(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml")])
    assert rc == 2


DEV_YAML = str(Path(__file__).resolve().parents[1] / "configs" / "dev.yaml")


def _one(rec, **changes):
    if (rec["dataset"], rec["method"], rec["run"]) == ("dev_musk", "so_e@r0.10_s0.25", 3):
        rec.update(changes)


@pytest.mark.parametrize("changes, msg", [
    ({"test_idx_hash": "other"}, "test_idx_hash"),
    ({"git_hash": "other"}, "provenance"),
    ({"config_hash": "other"}, "provenance"),
    ({"git_dirty": True}, "dirty"),
    ({"git_hash": None}, "unknown provenance"),
    ({"git_dirty": None}, "unknown provenance"),
    ({"config_hash": None}, "unknown provenance"),
])
def test_cli_refuses_unpaired_mixed_or_dirty_records(tmp_path, capsys, changes, msg):
    write_records(build(), tmp_path / "res", edit=lambda rec: _one(rec, **changes))
    rc = dev_select.main(["--results", str(tmp_path / "res"), "--config", DEV_YAML])
    assert rc == 2 and not (tmp_path / "res" / "selection.json").exists()
    assert msg in capsys.readouterr().err


def _dev_cfg(tmp_path, main_methods):
    import yaml
    raw = yaml.safe_load(Path(DEV_YAML).read_text())
    raw["main_methods"] = main_methods
    path = tmp_path / "dev.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("edit", [
    lambda ms: [m for m in ms if m != "wo_e23@r0.25_s0.25"],  # a grid id missing
    lambda ms: [m for m in ms if m != "bpso"],  # a baseline missing
    lambda ms: ms + ["bgwo"],  # an extra baseline
    lambda ms: ms + ["so_e@r0.50_s0.10"],  # an off-grid configuration
    lambda ms: ms + ["ga"],  # a duplicate
])
def test_method_lists_must_match_pre_registered_grid(tmp_path, capsys, edit):
    cfg_path = _dev_cfg(tmp_path, edit(list(CFG["main_methods"])))
    with pytest.raises(dev_select.InvalidMethodLists):
        dev_select.check_method_lists(load_config(cfg_path))
    write_records(build(), tmp_path / "res")
    rc = dev_select.main(["--results", str(tmp_path / "res"), "--config", str(cfg_path)])
    assert rc == 2 and not (tmp_path / "res" / "selection.json").exists()
    assert "main_methods" in capsys.readouterr().err


def test_method_lists_ok_in_any_order():
    dev_select.check_method_lists(CFG)
    dev_select.check_method_lists({**CFG, "main_methods": list(reversed(CFG["main_methods"]))})


def test_select_expects_offset_runs():
    """With run_offset the complete runs are offset+1..offset+R; offset 0 is unchanged."""
    off = dict(CFG, run_offset=100)
    df = build()
    shifted = df.assign(run=df["run"] + 100)
    assert dev_select.select(shifted, off)["chosen"] == dev_select.select(df, CFG)["chosen"]
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(df, off)  # runs 1..R are not the expected 101..110
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(shifted, CFG)
    with pytest.raises(dev_select.IncompleteResults):
        dev_select.select(shifted[~((shifted["run"] == 105) & (shifted["method"] == "ga"))], off)
