import json
import warnings

import numpy as np
import pandas as pd
import pytest

from phishfs.analysis.load import load_masks, load_runs
from phishfs.analysis.stability import mean_pairwise_jaccard, nogueira
from phishfs.analysis.stats import (a12, average_ranks, friedman, holm, nemenyi_cd,
                                    wilcoxon_paired)

METRICS = ["acc", "precision", "recall", "f1", "mcc", "auc", "fpr", "fnr"]


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_holm_caps_and_nan():
    out = holm([0.5, float("nan"), 0.9])
    assert out[0] == pytest.approx(1.0) and np.isnan(out[1]) and out[2] == pytest.approx(1.0)
    # NaN excluded from m: two valid p-values -> multipliers 2 and 1
    out = holm([0.01, float("nan"), 0.04])
    assert out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.04)


def test_wilcoxon_all_ties():
    assert wilcoxon_paired(np.ones(20), np.ones(20)) == 1.0


def test_wilcoxon_nan_handling():
    x = np.array([1.0, 2.0, np.nan, 4.0])
    assert np.isnan(wilcoxon_paired(np.array([np.nan]), np.array([1.0])))
    assert wilcoxon_paired(np.array([np.nan, 1.0]), np.array([np.nan, 1.0])) == 1.0
    assert 0 < wilcoxon_paired(x, x - 1.0) <= 1.0


def test_wilcoxon_matches_scipy():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=30) + 0.5, rng.normal(size=30)
    assert wilcoxon_paired(x, y) == pytest.approx(wilcoxon(x, y).pvalue)


def test_a12():
    assert a12([1, 2, 3], [1, 2, 3]) == 0.5 and a12([4, 5], [1, 2]) == 1.0
    assert a12([1, 2], [4, 5]) == 0.0


def test_ranks_higher_better():
    t = pd.DataFrame({"A": [0.9], "B": [0.8]}, index=["d1"])
    r = average_ranks(t)
    assert r["A"] == 1.0 and r["B"] == 2.0
    tie = pd.DataFrame({"A": [0.9, 0.5], "B": [0.9, 0.7], "C": [0.1, 0.7]})
    r = average_ranks(tie)
    assert r["A"] == pytest.approx((1.5 + 3) / 2)
    assert r["B"] == pytest.approx((1.5 + 1.5) / 2)
    assert r["C"] == pytest.approx((3 + 1.5) / 2)


def test_friedman():
    t = pd.DataFrame({"A": [3.0, 3.1, 3.2, 3.3], "B": [2.0, 2.1, 2.2, 2.3],
                      "C": [1.0, 1.1, 1.2, 1.3]})
    stat, p = friedman(t)
    assert stat == pytest.approx(8.0) and 0 < p < 0.05
    with pytest.raises(ValueError):
        friedman(t[["A", "B"]])
    with pytest.raises(ValueError):
        friedman(t.iloc[:1])


def test_cd():
    assert nemenyi_cd(10, 6) == pytest.approx(3.164 * np.sqrt(10 * 11 / (6 * 6)))
    assert nemenyi_cd(2, 5) == pytest.approx(1.960 * np.sqrt(2 * 3 / 30))
    assert nemenyi_cd(12, 6) == pytest.approx(3.268 * np.sqrt(12 * 13 / (6 * 6)))  # phase 2
    assert nemenyi_cd(15, 6) == pytest.approx(3.391 * np.sqrt(15 * 16 / (6 * 6)))  # phase 3
    for bad in (1, 16):
        with pytest.raises(ValueError):
            nemenyi_cd(bad, 5)
    with pytest.raises(ValueError):
        nemenyi_cd(5, 5, alpha=0.1)


def test_nogueira_identical():
    phi, lo, hi = nogueira(np.array([[1, 1, 0, 0]] * 5))
    assert phi == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_nogueira_disjoint():
    assert nogueira(np.array([[1, 0], [0, 1]]))[0] == pytest.approx(-1.0)


def test_nogueira_degenerate_and_errors():
    phi, lo, hi = nogueira(np.ones((4, 3)))
    assert (phi, lo, hi) == (1.0, 1.0, 1.0)
    phi, lo, hi = nogueira(np.array([[1, 1, 1], [0, 0, 0]]))
    assert phi == pytest.approx(-1.0)  # complementary extremes: maximally unstable
    with pytest.raises(ValueError):
        nogueira(np.array([[1, 0, 1]]))


def test_nogueira_zero_denominator_differing_rows():
    # every run selects all or none, with mean selection 0 or all -> only identical rows hit it
    phi, lo, hi = nogueira(np.zeros((3, 4)))
    assert (phi, lo, hi) == (1.0, 1.0, 1.0)


def test_nogueira_ci_deterministic_and_brackets():
    rng = np.random.default_rng(3)
    m = (rng.random((20, 12)) < 0.4).astype(int)
    a = nogueira(m)
    assert a == nogueira(m)
    assert a[1] <= a[2]
    assert -1.0 <= a[1] <= a[2] <= 1.0


def test_jaccard():
    m = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
    # pairs: (0,1)=1/2, (0,2)=0, (0,3)=0, (1,2)=0, (1,3)=0, (2,3)=1 (empty union)
    assert mean_pairwise_jaccard(m) == pytest.approx((0.5 + 1.0) / 6)
    assert mean_pairwise_jaccard(np.array([[1, 0, 1]] * 3)) == pytest.approx(1.0)


def _rec(dataset, method, run, alpha=0.99, block="main", mask=(1, 0, 1), nan_mcc=False):
    ds = {}
    for i, clf in enumerate(["xgb", "lgbm"]):
        d = {m: 0.5 + 0.01 * i for m in METRICS}
        d.update(train_time_s=1.0 + i, infer_ms_per_1k=2.0 + i)
        if nan_mcc and clf == "xgb":
            d["mcc"] = float("nan")
        else:
            d["mcc"] = 0.9 - 0.1 * run + 0.01 * i
        ds[clf] = d
    return {"dataset": dataset, "method": method, "run": run, "block": block, "alpha": alpha,
            "mask": list(mask), "feature_names": ["a", "b", "c"], "n_selected": sum(mask),
            "fitness": 0.1 * run, "err": 0.05, "fs_time_s": 3.0, "downstream": ds}


def _write(root, rec):
    p = (root / "raw" / rec["block"] / rec["dataset"] / rec["method"]
         / f"a{float(rec['alpha'])!r}" / f"run_{rec['run']:02d}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    return p


def test_load_runs_and_masks(tmp_path):
    # write out of order, one NaN mcc, one tmp file, one other block
    _write(tmp_path, _rec("d1", "abhho", 1, mask=(0, 1, 1)))
    _write(tmp_path, _rec("d1", "abhho", 0, mask=(1, 0, 1), nan_mcc=True))
    _write(tmp_path, _rec("d1", "hho", 0))
    _write(tmp_path, _rec("d1", "abhho", 0, block="ablation"))
    (tmp_path / "raw" / "main" / "d1" / "abhho" / "a0.99" / "run_02.json.123.tmp").write_text("{")
    df = load_runs(tmp_path, "main")
    assert len(df) == 6  # 3 records x 2 classifiers
    cols = (["dataset", "method", "alpha", "run", "classifier"] + METRICS
            + ["train_time_s", "infer_ms_per_1k", "n_selected", "fitness", "err", "fs_time_s"])
    assert list(df.columns) == cols
    row = df[(df.method == "abhho") & (df.run == 0) & (df.classifier == "xgb")].iloc[0]
    assert np.isnan(row["mcc"]) and row["n_selected"] == 2 and row["alpha"] == 0.99
    masks = load_masks(tmp_path, "main")
    assert set(masks) == {("d1", "abhho", 0.99), ("d1", "hho", 0.99)}
    m = masks[("d1", "abhho", 0.99)]
    assert m.dtype == bool and m.shape == (2, 3)
    assert m.tolist() == [[True, False, True], [False, True, True]]  # ordered by run


def test_load_empty(tmp_path):
    df = load_runs(tmp_path, "main")
    assert len(df) == 0 and "mcc" in df.columns and "classifier" in df.columns
    assert load_masks(tmp_path, "main") == {}
