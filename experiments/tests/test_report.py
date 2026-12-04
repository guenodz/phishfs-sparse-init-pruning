"""Report generation: LaTeX tables and figures from raw records, SHAP and saturation helpers."""
import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.datasets import make_classification

from phishfs import run as run_mod
from phishfs.analysis import compare, figures, saturation, shap_analysis, tables
from phishfs.analysis.__main__ import main
from phishfs.analysis.common import escape_tex
from phishfs.analysis.load import load_histories, load_runs
from phishfs.config import EXPERIMENTS_DIR, load_config
from phishfs.data.loaders import LOADERS
from phishfs.run import Job, run_unit

MAIN = ["abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr", "all"]
NAMES = ["ABHHO", "BHHO", "GA", "BPSO", "BGWO", "BWOA", "BSSA", "MI", "L1-LR", "All"]
METAH = ["abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa"]
CLFS = ["xgb", "dnn", "rf", "svm", "lr"]
DATASETS = {"phiusiil": "PhiUSIIL", "phiusiil_nosim": "PhiUSIIL (no URLSim)"}
FEATS = {"phiusiil": ["URLSimilarityIndex", "pct_ext#links", "a_b", "c&d", "e", "f"],
         "phiusiil_nosim": ["pct_ext#links", "a_b", "c&d", "e", "f"]}
RUNS = 3
SWEEP_ALPHAS = [0.9, 0.95]


def _record(rng, dataset, method, run, block, alpha, clfs):
    D = len(FEATS[dataset])
    p_sel = 0.8 if method == "abhho" else 0.5
    mask = (rng.random(D) < p_sel).astype(int)
    mask[0] = 1
    if method == "all":
        mask[:] = 1
    n_evals = 100 if method in METAH + ["bhho_xi"] else 1
    steps = np.arange(20, n_evals + 1, 20) if n_evals > 1 else np.array([1])
    best = np.minimum.accumulate(0.1 + 0.05 * rng.random(len(steps)))
    history = [[int(n), float(f)] for n, f in zip(steps, best)]
    downstream = {}
    for clf in clfs:
        d = {k: float(rng.uniform(0.85, 0.99)) for k in
             ("acc", "precision", "recall", "f1", "mcc", "auc")}
        d.update(fpr=float(rng.uniform(0, 0.1)), fnr=float(rng.uniform(0, 0.1)),
                 train_time_s=float(rng.uniform(0.1, 2)),
                 infer_ms_per_1k=float(rng.uniform(0.01, 3)))
        downstream[clf] = d
    if (dataset, method, run, block) == ("phiusiil_nosim", "ga", 2, "main"):
        downstream["xgb"]["mcc"] = float("nan")  # a failed metric: nanmean must skip it
    return {
        "dataset": dataset, "method": method, "run": run, "block": block, "alpha": alpha,
        "seed_split": 1, "seed_opt": 2, "test_idx_hash": "h", "n_nan_imputed": 0,
        "n_features_total": D, "mask": mask.tolist(), "feature_names": FEATS[dataset],
        "n_selected": int(mask.sum()), "fitness": history[-1][1], "err": 0.05,
        "n_evals": n_evals, "fs_time_s": float(rng.uniform(1, 10)), "history": history,
        "downstream": downstream, "config_hash": "c", "git_hash": "g", "git_dirty": False,
    }


def _write(root, rec):
    job = Job(rec["dataset"], rec["method"], rec["run"], rec["block"], rec["alpha"])
    path = run_mod.result_path(root, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


@pytest.fixture(scope="module")
def fake_results(tmp_path_factory):
    """2 datasets x 10 main methods x 3 runs, plus a bhho_xi ablation and a small sweep."""
    root = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(42)
    recs = []
    for ds in DATASETS:
        for r in range(1, RUNS + 1):
            recs += [_record(rng, ds, m, r, "main", 0.99, CLFS) for m in MAIN]
            recs.append(_record(rng, ds, "bhho_xi", r, "ablation", 0.99, ["xgb"]))
            for m in ("abhho", "bhho"):
                for a in SWEEP_ALPHAS:
                    if r <= 2:
                        recs.append(_record(rng, ds, m, r, "sweep", a, ["xgb"]))
    for rec in recs:
        _write(root, rec)
    main(["--results", str(root)])
    return root, recs


def _body_rows(tex):
    """Data rows between \\midrule and \\bottomrule (all tabulars in the file)."""
    rows, inside = [], False
    for line in tex.splitlines():
        s = line.strip()
        if s.startswith(r"\midrule"):
            inside = True
        elif s.startswith(r"\bottomrule"):
            inside = False
        elif inside and s.endswith(r"\\"):  # split on unescaped "&" (keeps empty cells)
            rows.append([c.strip() for c in re.split(r"(?<!\\)&", line.rstrip()[:-2])])
    return rows


def _fixture_mean(recs, ds, method, key, clf="xgb"):
    vals = [r["downstream"][clf][key] if key != "n_selected" else r["n_selected"]
            for r in recs if r["block"] == "main" and r["dataset"] == ds and r["method"] == method]
    return np.nanmean(vals), np.nanstd(vals, ddof=1)


# --- outputs from records ---------------------------------------------------------------

def test_all_record_outputs_exist(fake_results):
    root, _ = fake_results
    t, f = root / "tables", root / "figures"
    for name in ["main_mcc_xgb", "n_features", "wilcoxon_holm", "secondary_dnn",
                 "secondary_rf", "secondary_svm", "secondary_lr", "ablation", "stability",
                 "cost", "friedman", "saturation_sidebyside", "feature_agreement"]:
        assert (t / f"{name}.tex").is_file(), name
    for ds in DATASETS:
        assert (f / f"convergence_{ds}.pdf").is_file()
        assert (f / f"stability_heatmap_{ds}.pdf").is_file()
    for name in ["cd_ranks", "alpha_sweep", "alpha_sweep_f1"]:
        assert (f / f"{name}.pdf").is_file(), name
    for tex in t.glob("*.tex"):
        txt = tex.read_text()
        assert r"\toprule" in txt and r"\bottomrule" in txt, tex.name


def test_main_table_rows_and_values(fake_results):
    root, recs = fake_results
    tex = (root / "tables" / "main_mcc_xgb.tex").read_text()
    assert r"\toprule" in tex
    rows = _body_rows(tex)
    assert [r[0] for r in rows] == NAMES
    for row, method in zip(rows, MAIN):
        for cell, ds in zip(row[1:], DATASETS):
            mean, std = _fixture_mean(recs, ds, method, "mcc")
            assert f"{mean:.4f}" in cell and f"{std:.4f}" in cell, (method, ds, cell)


def test_n_features_table_values(fake_results):
    root, recs = fake_results
    rows = _body_rows((root / "tables" / "n_features.tex").read_text())
    assert [r[0] for r in rows] == NAMES
    for row, method in zip(rows, MAIN):
        for cell, ds in zip(row[1:], DATASETS):
            mean, _ = _fixture_mean(recs, ds, method, "n_selected")
            assert f"{mean:.1f}" in cell


def test_secondary_tables_have_no_markers(fake_results):
    root, recs = fake_results
    tex = (root / "tables" / "secondary_dnn.tex").read_text()
    assert "^{+}" not in tex and "^{-}" not in tex and "escriptive" in tex
    mean, _ = _fixture_mean(recs, "phiusiil", "bgwo", "f1", clf="dnn")
    assert f"{mean:.4f}" in tex


def test_wilcoxon_rows_per_dataset_and_endpoint(fake_results):
    root, _ = fake_results
    rows = _body_rows((root / "tables" / "wilcoxon_holm.tex").read_text())
    for label in DATASETS.values():
        mine = [r for r in rows if r[0] == label]
        assert len(mine) == 9
        assert [r[1] for r in mine] == NAMES[1:]
        for r in mine:  # (n, p, p_Holm, A12) for MCC and for n_selected
            assert len(r) == 2 + 4 + 4
            if (label, r[1]) != ("PhiUSIIL (no URLSim)", "GA"):
                assert r[2] == "3" and r[6] == "3"
    ga = [r for r in rows if r[0] == "PhiUSIIL (no URLSim)" and r[1] == "GA"][0]
    assert ga[2] == "2" and ga[6] == "3"  # one NaN MCC pair dropped for MCC only


def test_ablation_and_stability_tables(fake_results):
    root, recs = fake_results
    rows = _body_rows((root / "tables" / "ablation.tex").read_text())
    assert len(rows) == 2 * 3
    xi = [r for r in recs if r["method"] == "bhho_xi" and r["dataset"] == "phiusiil"]
    mean = np.mean([r["downstream"]["xgb"]["mcc"] for r in xi])
    f1 = np.mean([r["downstream"]["xgb"]["f1"] for r in xi])
    xi_row = [r for r in rows if r[1] == r"BHHO+$\xi$"][0]
    assert len(xi_row) == 7 and f"{mean:.4f}" in xi_row[4] and f"{f1:.4f}" in xi_row[5]
    assert "F1 (XGB)" in (root / "tables" / "ablation.tex").read_text()
    stab = (root / "tables" / "stability.tex").read_text()
    assert len(_body_rows(stab)) == 2 * 10


def test_escape_tex():
    assert escape_tex("pct_ext#links & 50%") == r"pct\_ext\#links \& 50\%"
    assert escape_tex("a{b}~^\\") == r"a\{b\}\textasciitilde{}\textasciicircum{}\textbackslash{}"


def test_feature_agreement(fake_results):
    root, recs = fake_results
    rows = {r[0]: r for r in _body_rows((root / "tables" / "feature_agreement.tex").read_text())}
    for ds, label in DATASETS.items():
        agreed = []
        for j, name in enumerate(FEATS[ds]):
            ok = True
            for m in MAIN[:-1]:  # every selecting method (All excluded)
                sel = [r["mask"][j] for r in recs if r["block"] == "main"
                       and r["dataset"] == ds and r["method"] == m]
                ok &= np.mean(sel) >= 0.5
            if ok:
                agreed.append(escape_tex(name))
        assert rows[label][1] == "9"
        assert rows[label][-1] == (", ".join(agreed) if agreed else "none")
    assert "URLSimilarityIndex" in rows["PhiUSIIL"][-1]  # mask[0] is always selected


# --- computation helpers -----------------------------------------------------------------

def test_convergence_xlabel(fake_results):
    root, _ = fake_results
    hists = load_histories(root, "main")
    fig = figures.convergence_figure(hists, "phiusiil", 0.99)
    assert fig.axes[0].get_xlabel() == "Fitness evaluations"
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert labels == NAMES[:7]
    figures.plt.close(fig)


def test_step_interp_forward_fills():
    hist = np.array([[20, 0.5], [40, 0.4], [60, 0.4], [80, 0.1]])
    got = figures.step_interp(hist, np.array([20, 30, 40, 79, 80, 100]))
    np.testing.assert_allclose(got, [0.5, 0.5, 0.4, 0.4, 0.1, 0.1])


def test_evals_to_best():
    hist = np.array([[20, 0.5], [40, 0.3], [60, 0.3], [80, 0.3]])
    assert compare.evals_to_best({"history": hist}) == 40
    assert compare.evals_to_best({"history": np.array([[20, 0.2]])}) == 20


def _df(ds, values_by_method, n_sel_by_method, runs):
    rows = []
    for m in MAIN:
        for r in range(1, runs + 1):
            rows.append({"dataset": ds, "method": m, "alpha": 0.99, "run": r,
                         "classifier": "xgb", "mcc": values_by_method[m][r - 1],
                         "n_selected": n_sel_by_method[m][r - 1]})
    return pd.DataFrame(rows)


def test_markers_direction_and_bold():
    runs = 10
    base = np.linspace(0.80, 0.89, runs)
    mcc = {m: base for m in MAIN}
    mcc["abhho"] = base + 0.05
    mcc["bhho"] = base  # ABHHO better in every run -> "+"
    mcc["ga"] = base + 0.08 + 0.001 * np.arange(runs)  # ABHHO worse in every run -> "-"
    mcc["bwoa"] = mcc["abhho"]  # identical -> p = 1, no marker
    nsel = {m: 10.0 + np.arange(runs) for m in MAIN}
    nsel["abhho"] = np.full(runs, 4.5)  # fewer features in every run
    df = _df("tan2018", mcc, nsel, runs)
    comp = compare.vs_reference(df, "abhho", MAIN)
    row = comp[(comp.method == "bhho") & (comp.endpoint == "n_selected")].iloc[0]
    assert row.a12 == 1.0 and row.sign == 1  # fewer features = ABHHO better
    row = comp[(comp.method == "ga") & (comp.endpoint == "mcc")].iloc[0]
    assert row.a12 < 0.5 and row.sign == -1 and row.p_holm < 0.05  # A12 is unpaired
    rows = dict((r[0], r[1]) for r in _body_rows(tables.endpoint_table(df, comp, "mcc")))
    assert rows["BHHO"].endswith("$^{+}$") and rows["GA"].endswith("$^{-}$")
    assert rows["GA"].startswith(r"\textbf{") and not rows["ABHHO"].startswith(r"\textbf{")
    assert "$^{" not in rows["ABHHO"] and "$^{" not in rows["BWOA"]
    ranks = dict((r[0], r[1]) for r in _body_rows(tables.endpoint_table(df, comp, "n_selected")))
    assert ranks["ABHHO"].startswith(r"\textbf{4.5}") and ranks["BHHO"].endswith("$^{+}$")


def test_sign_follows_signed_rank_statistic_not_median():
    runs = 9
    d = np.array([0, 0, 0, 0, 0, 1, 1, 1, -5], dtype=float)  # median 0, mean < 0, W+ > W-
    mcc = {m: np.full(runs, 0.5) for m in MAIN}
    mcc["abhho"] = 0.5 + d
    mcc["bwoa"] = mcc["abhho"]  # all differences zero
    nsel = {m: np.full(runs, 5.0) for m in MAIN}
    nsel["abhho"] = 5.0 - d  # fewer features where d > 0
    nsel["bwoa"] = nsel["abhho"]
    comp = compare.vs_reference(_df("tan2018", mcc, nsel, runs), "abhho", MAIN)
    for ep in ("mcc", "n_selected"):
        assert comp[(comp.method == "bhho") & (comp.endpoint == ep)].iloc[0].sign == 1
        assert comp[(comp.method == "bwoa") & (comp.endpoint == ep)].iloc[0].sign == 0


def test_vs_reference_pairs_by_run_and_drops_nan():
    runs = 4
    mcc = {m: np.array([0.5, 0.6, 0.7, 0.8]) for m in MAIN}
    mcc["bhho"] = np.array([0.4, np.nan, 0.6, 0.7])
    nsel = {m: np.full(runs, 3.0) for m in MAIN}
    df = _df("tan2018", mcc, nsel, runs).sample(frac=1, random_state=1)  # shuffled rows
    comp = compare.vs_reference(df, "abhho", MAIN)
    row = comp[(comp.method == "bhho") & (comp.endpoint == "mcc")].iloc[0]
    assert row.n == 3 and row.sign == 1 and row.a12 == pytest.approx(6.5 / 9)
    assert len(comp) == 2 * 9


def test_friedman_drops_nan_datasets():
    df = pd.concat([
        _df(ds, {m: np.full(3, 0.5 + 0.01 * i + 0.001 * k) for i, m in enumerate(MAIN)},
            {m: np.full(3, 5.0) for m in MAIN}, 3)
        for k, ds in enumerate(["tan2018", "uci_phish", "hannousse2021"])])
    df.loc[(df.dataset == "hannousse2021") & (df.method == "mi"), "mcc"] = np.nan
    res = compare.rank_summary(df)
    assert res["dropped"] == ["hannousse2021"] and res["n"] == 2
    assert res["ranks"].idxmin() == "all"
    tex = tables.friedman_table(res)
    assert "dropped" in tex.lower() and "Hannousse-2021" in tex and r"\chi^2_F" in tex


def test_convergence_without_metaheuristics_has_no_legend():
    hists = {("tan2018", "mi", 0.99): [np.array([[1, 0.2]])]}
    fig = figures.convergence_figure(hists, "tan2018", 0.99)
    assert fig.axes[0].get_legend() is None
    figures.plt.close(fig)


# --- SHAP and saturation on synthetic arrays ----------------------------------------------

def test_shap_helpers(tmp_path):
    X, y = make_classification(600, 5, n_informative=2, n_redundant=0, random_state=0)
    masks = np.array([[1, 1, 0, 0, 1], [1, 0, 0, 1, 1], [1, 1, 0, 0, 0], [0, 1, 0, 0, 1]],
                     dtype=bool)
    idx, freq = shap_analysis.shap_subset(masks)
    assert idx.tolist() == [0, 1, 4]
    np.testing.assert_allclose(freq, [0.75, 0.75, 0, 0.25, 0.75])
    sv, X_s = shap_analysis.explain(X[:400, idx], y[:400], X[400:, idx], seed=0, n_rows=150)
    assert sv.shape == X_s.shape == (150, 3)
    again, _ = shap_analysis.explain(X[:400, idx], y[:400], X[400:, idx], seed=0, n_rows=150)
    np.testing.assert_allclose(sv, again)
    names = ["f#0", "f_1", "f4"]
    top = shap_analysis.top_features(sv, names, k=15)
    assert len(top) == 3 and list(top.columns) == ["feature", "mean_abs_shap"]
    assert top.mean_abs_shap.is_monotonic_decreasing
    tex = shap_analysis.top_table(top, freq[idx], names, "tan2018")
    assert r"\toprule" in tex and r"f\#0" in tex
    out = tmp_path / "shap.pdf"
    shap_analysis.beeswarm(sv, X_s, names, out)
    assert out.stat().st_size > 0


def test_single_feature_accuracy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 700)
    X = np.column_stack([y + 0.01 * rng.random(700), rng.random(700), rng.random(700)])
    res = saturation.single_feature_accuracy(X, y, ["leak", "noise1", "noise2"], n_sample=500)
    assert list(res.feature)[0] == "leak" and res.iloc[0].acc_mean == 1.0
    assert res.set_index("feature").loc["noise1", "acc_mean"] < 0.7
    assert {"acc_mean", "acc_std"} <= set(res.columns)
    tex = saturation.saturation_table(res, majority=0.5, n_rows=500)
    assert r"\toprule" in tex and len(_body_rows(tex)) == 3


# --- shared split preparation ---------------------------------------------------------

def test_prepare_split_matches_run_unit(monkeypatch, tmp_path):
    X, y = make_classification(800, 6, random_state=0)
    X[::50, 2] = np.nan
    frame = pd.DataFrame(X, columns=[f"c{i}" for i in range(6)])
    monkeypatch.setitem(LOADERS, "synthetic", lambda data_dir: (frame, y))
    cfg = load_config(EXPERIMENTS_DIR / "configs" / "smoke.yaml")
    cfg.update(budget=40, classifiers=["xgb"], data_dir=tmp_path / "data")
    sp = run_mod.prepare_split("synthetic", 1, cfg)
    rec = run_unit(Job("synthetic", "all", 1, "main", 0.99), cfg)
    assert sp.test_idx_hash == rec["test_idx_hash"] and sp.seed_split == rec["seed_split"]
    assert sp.feature_names == rec["feature_names"] and sp.n_nan == rec["n_nan_imputed"] > 0
    assert sp.X_tr.shape == (560, 6) and sp.X_te.shape == (240, 6)
    assert not np.isnan(sp.X_tr).any() and not np.isnan(sp.X_te).any()
    np.testing.assert_allclose(sp.X_tr.min(axis=0), 0)
    np.testing.assert_allclose(sp.X_tr.max(axis=0), 1)


def test_cli_skips_data_parts_without_data(fake_results, tmp_path, capsys):
    root, _ = fake_results
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "no_data"),
                                   "datasets": list(DATASETS)}))
    main(["--results", str(root), "--config", str(cfg)])
    out = capsys.readouterr().out
    assert re.search(r"skip.*SHAP.*phiusiil", out) and re.search(r"skip.*saturation", out)
    assert not list((root / "tables").glob("shap_top15_*.tex"))
    assert (root / "tables" / "main_mcc_xgb.tex").is_file()


def test_load_runs_view_matches_fixture(fake_results):
    root, recs = fake_results
    df = load_runs(root, "main")
    assert len(df) == len(DATASETS) * len(MAIN) * RUNS * len(CLFS)


def test_load_env_prefers_newest_launch_then_legacy(tmp_path):
    from phishfs.analysis.__main__ import load_env
    assert load_env(tmp_path) is None
    env = tmp_path / "env"
    env.mkdir()
    (env / "env.json").write_text(json.dumps({"cpu": "legacy"}))
    assert load_env(tmp_path) == {"cpu": "legacy"}
    for name, cpu in (("launch-20260102T030405Z", "old"), ("launch-20260102T030405Z-1", "newer")):
        (env / f"{name}.json").write_text(json.dumps({"cpu": cpu}))
    assert load_env(tmp_path) == {"cpu": "newer"}


def test_evals_to_best_uses_improvements():
    rec = {"history": [[20, 0.5], [40, 0.3]], "improvements": [[1, 0.6], [7, 0.5], [33, 0.3]]}
    assert compare.evals_to_best(rec) == 33
    # old record without improvements: quantised history fallback
    assert compare.evals_to_best({"history": rec["history"]}) == 40
    assert compare.evals_to_best({"history": rec["history"], "improvements": []}) == 40


def _copy_results(root, tmp_path):
    import shutil
    dst = tmp_path / "res"
    shutil.copytree(root, dst)
    return dst


def _edit_record(root, dataset, method, run, **changes):
    path, = root.glob(f"raw/main/{dataset}/{method}/*/run_{run:02d}.json")
    rec = json.loads(path.read_text())
    rec.update(changes)
    path.write_text(json.dumps(rec))


def test_provenance_mixed_warns(fake_results, tmp_path, capsys):
    root, _ = fake_results
    dst = _copy_results(root, tmp_path)
    _edit_record(dst, "phiusiil", "bhho", 1, git_hash="other")
    assert main(["--results", str(dst)]) == 0
    err = capsys.readouterr().err
    assert "MIXED PROVENANCE" in err
    assert "other" in err


def test_provenance_single_is_quiet(fake_results, capsys):
    root, _ = fake_results
    assert main(["--results", str(root)]) == 0
    assert "MIXED PROVENANCE" not in capsys.readouterr().err


def test_provenance_summary_counts(fake_results, tmp_path):
    from phishfs.analysis.load import provenance_summary
    root, recs = fake_results
    dst = _copy_results(root, tmp_path)
    _edit_record(dst, "phiusiil", "bhho", 1, git_hash="other", git_dirty=True)
    summ = provenance_summary(dst)
    assert sum(s["n"] for s in summ) == len(recs)
    assert {(s["git_hash"], s["git_dirty"]): s["n"] for s in summ} == {
        ("g", False): len(recs) - 1, ("other", True): 1}


def test_pairing_mismatch_errors(fake_results, tmp_path, capsys):
    root, _ = fake_results
    dst = _copy_results(root, tmp_path)
    _edit_record(dst, "phiusiil", "ga", 2, test_idx_hash="different")
    with pytest.raises(SystemExit) as exc:
        main(["--results", str(dst)])
    assert exc.value.code not in (0, None)
    assert "phiusiil" in capsys.readouterr().err


def test_check_pairing_ok_and_raises(fake_results, tmp_path):
    from phishfs.analysis.load import check_pairing
    root, _ = fake_results
    check_pairing(root)
    dst = _copy_results(root, tmp_path)
    _edit_record(dst, "phiusiil", "ga", 2, test_idx_hash="different")
    with pytest.raises(ValueError, match="phiusiil"):
        check_pairing(dst)


def test_ablation_caption_exact_when_improvements():
    df = pd.DataFrame([{"dataset": "phiusiil", "method": m, "alpha": 0.99, "run": r,
                        "classifier": "xgb", "fitness": 0.1, "n_selected": 3, "mcc": 0.9,
                        "f1": 0.9} for m in ("bhho", "abhho") for r in (1, 2)])
    key = lambda m: ("phiusiil", m, 0.99)  # noqa: E731
    exact = {key(m): [{"history": [[20, 0.1]], "improvements": [[1, 0.2], [7, 0.1]]}] * 2
             for m in ("bhho", "abhho")}
    old = {key(m): [{"history": [[20, 0.1]]}] * 2 for m in ("bhho", "abhho")}
    assert "exact evaluation count" in tables.ablation_table(df, exact, 0.99)
    assert "exact evaluation count" not in tables.ablation_table(df, old, 0.99)


# --- configurable reference method ---------------------------------------------------------

def _analysis_cfg(tmp_path, **extra):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "no_data"),
                                   "datasets": list(DATASETS), **extra}))
    return cfg


def test_reference_from_config(fake_results, tmp_path):
    root, _ = fake_results
    dst = _copy_results(root, tmp_path)
    assert main(["--results", str(dst), "--config",
                 str(_analysis_cfg(tmp_path, reference_method="ga"))]) == 0
    tex = (dst / "tables" / "wilcoxon_holm.tex").read_text()
    rows = _body_rows(tex)
    assert len(rows) == 2 * 9
    for ds in ("PhiUSIIL", "PhiUSIIL (no URLSim)"):
        assert [r[1] for r in rows if r[0] == ds] == [n for n in NAMES if n != "GA"]
    assert "GA vs each method" in tex and "ABHHO vs each method" not in tex
    assert "GA is" in (dst / "tables" / "main_mcc_xgb.tex").read_text()
    # the sweep figure uses cfg["sweep_methods"]; the default pair still draws
    assert (dst / "figures" / "alpha_sweep.pdf").is_file()


def test_null_reference_skips_reference_outputs(fake_results, tmp_path, capsys):
    root, _ = fake_results
    dst = _copy_results(root, tmp_path)
    shutil.rmtree(dst / "tables")  # start from no outputs
    assert main(["--results", str(dst), "--config",
                 str(_analysis_cfg(tmp_path, reference_method=None))]) == 0
    out = capsys.readouterr().out
    assert "reference_method is null" in out
    assert not (dst / "tables" / "wilcoxon_holm.tex").exists()
    tex = (dst / "tables" / "main_mcc_xgb.tex").read_text()
    assert "$^{+}$" not in tex and "Wilcoxon" not in tex
    assert len(_body_rows(tex)) == 10  # descriptive table still written
    assert not list((dst / "tables").glob("shap_top15_*.tex"))


def test_vs_reference_other_reference_and_none():
    runs = 6
    mcc = {m: np.linspace(0.5, 0.6, runs) + 0.01 * i for i, m in enumerate(MAIN)}
    nsel = {m: np.full(runs, 5.0) for m in MAIN}
    df = _df("tan2018", mcc, nsel, runs)
    comp = compare.vs_reference(df, "ga", MAIN)
    assert set(comp.method) == set(MAIN) - {"ga"} and len(comp) == 2 * 9
    assert compare.vs_reference(df, None, MAIN).empty


def test_sweep_methods_from_config(fake_results, tmp_path):
    root, _ = fake_results
    main_df = load_runs(root, "main")
    sweep_df = load_runs(root, "sweep")
    fig = figures.alpha_sweep_figure(main_df, sweep_df, 0.99, "mcc", sweep_methods=["bhho"])
    assert fig.axes[0].get_legend_handles_labels()[1] == ["BHHO"]
    figures.plt.close(fig)


def test_convergence_uses_main_methods_and_reference_label(fake_results):
    root, _ = fake_results
    hists = load_histories(root, "main")
    fig = figures.convergence_figure(hists, "phiusiil", 0.99,
                                     main_methods=["ga", "bhho", "bpso", "mi", "all"],
                                     reference="ga")
    assert fig.axes[0].get_legend_handles_labels()[1] == ["GA", "BHHO", "BPSO"]
    figures.plt.close(fig)


def test_proposed_reference_labels_and_plain_style():
    new = "so_e@r0.25_s0.10"
    methods = [new, "so_plain", "so_e1", "ga", "mi", "all"]
    runs = 6
    rows = [{"dataset": "tan2018", "method": m, "alpha": 0.99, "run": r, "classifier": "xgb",
             "mcc": 0.8 + 0.01 * i + 0.001 * r, "n_selected": 5.0 + i + 0.1 * r}
            for i, m in enumerate(methods) for r in range(1, runs + 1)]
    df = pd.DataFrame(rows)
    comp = compare.vs_reference(df, new, methods)
    assert list(comp.method[:5]) == methods[1:]
    tex = tables.endpoint_table(df, comp, "mcc", main_methods=methods, reference=new)
    assert [r[0] for r in _body_rows(tex)] == ["Proposed (SO-E)", "BSO", "SO-E1", "GA", "MI",
                                               "All"]
    assert "Proposed (SO-E) is significantly better" in tex
    assert "Proposed (SO-E) vs each method" in tables.wilcoxon_table(
        comp, main_methods=methods, reference=new)
    summary = compare.rank_summary(df, methods)
    assert list(summary["ranks"].index)[0] in methods


# --- phase 2: pre-registered success criterion (spec 1) ----------------------------------

NEW = "so_e23@r0.25_s0.10"
P2_MAIN = [NEW, "so_plain", "abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr",
           "all"]
P2_DATASETS = ["phiusiil", "phiusiil_nosim", "uci_phish", "tan2018", "hannousse2021",
               "vrbancic2020"]
P2_RUNS = 10


def _p2_df(c1=None, c2_fail=None, mi_fewer=False, all_fewer=False):
    """12 main methods x 6 datasets x 10 runs, XGB rows; every paired difference distinct, so
    a one-sided win in all runs gives the exact p = 2/1024 and Holm(11) = 0.0215 < 0.05.

    MCC: ga is the best baseline everywhere; NEW beats it in every run unless c1[ds] is "lose"
    (worse in every run) or "tie" (alternating, not significant). Features: NEW selects fewer
    than every method, except those in c2_fail[ds] (NEW selects more), mi when mi_fewer and
    all when all_fewer.
    """
    c1, c2_fail = c1 or {}, c2_fail or {}
    rows = []
    for ds in P2_DATASETS:
        for j, m in enumerate(P2_MAIN):
            for r in range(1, P2_RUNS + 1):
                ga = 0.90 + 0.0001 * r
                if m == "ga":
                    mcc = ga
                elif m == NEW:
                    step = 0.0005 + 0.001 * r
                    mcc = {"lose": ga - step, "tie": ga + (-1) ** r * step}.get(
                        c1.get(ds), ga + step)
                else:
                    mcc = 0.70 + 0.01 * j + 0.0001 * j * r
                if m == NEW:
                    n = 5.0 + 0.1 * r
                elif m in c2_fail.get(ds, ()) or (m == "mi" and mi_fewer) or (
                        m == "all" and all_fewer):
                    n = 1.0 + 0.03 * r
                elif m == "all":
                    n = 40.0
                else:
                    n = 20.0 + j + 0.37 * r
                rows.append({"dataset": ds, "method": m, "alpha": 0.99, "run": r,
                             "classifier": "xgb", "mcc": mcc, "f1": mcc, "n_selected": n,
                             "fitness": 0.1})
    return pd.DataFrame(rows)


def test_c1_fails_on_one_dataset_loss():
    from phishfs.analysis import success
    df = _p2_df(c1={"tan2018": "lose", "uci_phish": "tie"})
    res = success.evaluate(df, NEW, P2_MAIN)
    comp = compare.vs_reference(df, NEW, P2_MAIN)
    assert res["datasets"] == P2_DATASETS
    for ds in P2_DATASETS:
        d = res["per_dataset"][ds]
        assert d["best_baseline"] == "ga"
        row = comp[(comp.dataset == ds) & (comp.endpoint == "mcc") & (comp.method == "ga")].iloc[0]
        assert d["c1_p_holm"] == pytest.approx(row.p_holm) and d["c1_sign"] == row.sign
        assert d["c1"] is (ds != "tan2018")
        assert d["c2"] is True
    assert res["per_dataset"]["tan2018"]["c1_p_holm"] < 0.05
    assert res["per_dataset"]["tan2018"]["c1_direction"] == "worse"
    assert res["per_dataset"]["uci_phish"]["c1_p_holm"] >= 0.05  # tie: not significant
    assert res["c1_all"] is False and res["c2_count"] == 6 and res["overall"] is False
    assert res["complete"] is True
    part = success.evaluate(df[~((df.dataset == "tan2018") & (df.method == "bpso"))], NEW,
                            P2_MAIN)
    assert part["complete"] is False
    tan = part["per_dataset"]["tan2018"]
    assert tan["missing_methods"] == ["bpso"]
    assert tan["c1"] is False and tan["c2"] is False and tan["c2p"] is False
    assert tan["features"]["bpso"]["direction"] == "missing"
    assert part["per_dataset"]["uci_phish"]["c2"] is True
    assert part["per_dataset"]["uci_phish"]["features"]["ga"]["n"] == P2_RUNS


def test_c2_counts_datasets_and_excludes_all():
    from phishfs.analysis import success
    fails = {"tan2018": ["bpso"], "vrbancic2020": ["so_plain"]}
    res = success.evaluate(_p2_df(c2_fail=fails, all_fewer=True), NEW, P2_MAIN)
    for ds in P2_DATASETS:
        d = res["per_dataset"][ds]
        assert "all" not in d["c2_baselines"] and NEW not in d["c2_baselines"]
        assert len(d["c2_baselines"]) == 10
        assert d["features"]["all"]["direction"] == "more"  # recorded, but not a C2 condition
        assert d["c2"] is (ds not in fails)
    assert res["per_dataset"]["tan2018"]["features"]["bpso"]["direction"] == "more"
    assert res["c2_count"] == 4 and res["c2"] is True
    assert res["c1_all"] is True and res["overall"] is True


def test_c2prime_metaheuristics_only():
    from phishfs.analysis import success
    res = success.evaluate(_p2_df(mi_fewer=True), NEW, P2_MAIN)
    for ds in P2_DATASETS:
        d = res["per_dataset"][ds]
        assert d["c2p_baselines"] == ["so_plain", "abhho", "bhho", "ga", "bpso", "bgwo", "bwoa",
                                      "bssa"]
        assert d["c2"] is False and d["c2p"] is True
    assert res["c2_count"] == 0 and res["c2p_count"] == 6
    assert res["c2"] is False and res["overall"] is False  # C2' cannot substitute for C2


def test_overall_requires_c1_and_c2():
    from phishfs.analysis import success
    three = {ds: ["ga"] for ds in P2_DATASETS[3:]}
    res = success.evaluate(_p2_df(c2_fail=three), NEW, P2_MAIN)
    assert res["c1_all"] is True and res["c2_count"] == 3 and res["overall"] is False
    four = {ds: ["ga"] for ds in P2_DATASETS[4:]}
    res = success.evaluate(_p2_df(c2_fail=four), NEW, P2_MAIN)
    assert res["c1_all"] is True and res["c2_count"] == 4 and res["overall"] is True
    assert "at least 4" in res["preregistration"]
    # no datasets at all is never a success
    empty = success.evaluate(_p2_df().iloc[0:0], NEW, P2_MAIN)
    assert empty["c1_all"] is False and empty["overall"] is False


def test_missing_dataset_counts_as_not_met():
    from phishfs.analysis import success
    fails = {"hannousse2021": ["ga"]}  # C2 on the 4 other present datasets
    df = _p2_df(c2_fail=fails)
    df = df[df.dataset != "vrbancic2020"]
    res = success.evaluate(df, NEW, P2_MAIN, datasets=P2_DATASETS)
    assert res["datasets"] == P2_DATASETS and res["datasets_missing"] == ["vrbancic2020"]
    v = res["per_dataset"]["vrbancic2020"]
    assert v["reference_present"] is False and not (v["c1"] or v["c2"] or v["c2p"])
    assert res["c1_count"] == 5 and res["c1_all"] is False and res["c2_count"] == 4
    assert res["complete"] is False and res["overall"] is False
    # without the configured list the missing dataset would be invisible
    assert success.evaluate(df, NEW, P2_MAIN)["c1_all"] is True
    assert len(_body_rows(success.success_table(res))) == 7


def test_ablation_param_mismatches():
    ref = "so_e23@r0.25_s0.10"
    ok = ["so_e2@r0.25", "so_e@r0.25_s0.10", "ga_e@r0.25_s0.10", "so_e1"]
    assert tables.ablation_param_mismatches(ref, ok) == []
    assert tables.ablation_param_mismatches(
        ref, ["so_e2@r0.10", "ga_e@r0.25_s0.25", "so_e@r0.25_s0.10"]) == [
        "so_e2@r0.10", "ga_e@r0.25_s0.25"]


def test_success_tex_states_rule_and_outcome():
    from phishfs.analysis import success
    res = success.evaluate(_p2_df(c1={"tan2018": "lose"}), NEW, P2_MAIN)
    tex = success.success_table(res)
    assert r"\toprule" in tex and "Holm" in tex and "at least 4" in tex
    rows = _body_rows(tex)
    assert len(rows) == 6 + 1
    tan = next(r for r in rows if r[0] == "Tan-2018")
    assert "GA" in tan[1] and "no" in tan
    assert rows[-1][0] == "Overall"


# --- phase 2: E-ablation table and ga_e comparison ----------------------------------------

def _p2_block(methods, runs=4, mcc0=0.8):
    rows = []
    for i, m in enumerate(methods):
        for r in range(1, runs + 1):
            rows.append({"dataset": "tan2018", "method": m, "alpha": 0.99, "run": r,
                         "classifier": "xgb", "mcc": mcc0 + 0.01 * i + 0.001 * r,
                         "f1": 0.7 + 0.01 * i, "n_selected": 10.0 + i, "fitness": 0.1 + 0.01 * i})
    return pd.DataFrame(rows)


def _progress(methods, runs=4, at=None):
    return {("tan2018", m, 0.99): [{"history": [[20, 0.1]],
                                    "improvements": [[1, 0.3], [at or 100 + i, 0.1]]}] * runs
            for i, m in enumerate(methods)}


@pytest.mark.parametrize("ref, abl, want", [
    ("so_e23@r0.25_s0.10", ["so_e2@r0.25", "so_e@r0.25_s0.10", "ga_e@r0.25_s0.10"],
     ["BSO", "SO-E2 (ρ=0.25)", "SO-E (ρ=0.25, s=0.10)", "Proposed (SO-E23)", "GA",
      "GA-E (ρ=0.25, s=0.10)"]),
    ("wo_e@r0.10_s0.25", ["wo_e1", "wo_e12@r0.10", "ga_e@r0.10_s0.25"],
     ["BWO", "WO-E1", "WO-E12 (ρ=0.10)", "Proposed (WO-E)", "GA", "GA-E (ρ=0.10, s=0.25)"]),
])
def test_e_ablation_rows(ref, abl, want):
    core = ref.split("_")[0]
    main_ms = [ref, f"{core}_plain", "ga", "bpso"]
    main_df = _p2_block(main_ms)
    abl_df = _p2_block(abl, mcc0=0.5)
    tex = tables.e_ablation_table(main_df, abl_df, _progress(main_ms), _progress(abl, at=77),
                                  0.99, ref, abl)
    rows = _body_rows(tex)
    assert [r[1] for r in rows] == [w.replace("ρ", "$\\rho$").replace("s=", "$s$=")
                                    for w in want]
    assert len({r[1] for r in rows}) == len(rows)
    # main-block rows come from the main block, ablation rows from the ablation block
    by = {r[1]: r for r in rows}
    plain = main_df[main_df.method == f"{core}_plain"]
    assert by["B" + core.upper()][2].startswith(f"{plain.mcc.mean():.4f}")
    first_abl = abl_df[abl_df.method == abl[0]]
    assert rows[1][2].startswith(f"{first_abl.mcc.mean():.4f}")
    assert rows[1][4].startswith(f"{first_abl.n_selected.mean():.1f}")
    assert rows[1][6] == "77.0" + " $\\pm$ 0.0"  # exact evals-to-best from the improvement log
    assert "exact evaluation count" in tex and "bpso" not in tex.lower()


def test_ga_e_comparison_holm_two_endpoints():
    runs = 10
    rows = []
    for ds in ("tan2018", "uci_phish"):
        for r in range(1, runs + 1):
            ga_e = {"mcc": 0.9 + 0.0001 * r, "n_selected": 20.0 + 0.37 * r}
            if ds == "tan2018":  # NEW better on MCC in every run, more features in every run
                new = {"mcc": ga_e["mcc"] + 0.0005 + 0.001 * r, "n_selected": 30.0 + 0.1 * r}
            else:  # alternating MCC (not significant), fewer features in every run
                new = {"mcc": ga_e["mcc"] + (-1) ** r * (0.0005 + 0.001 * r),
                       "n_selected": 5.0 + 0.1 * r}
            for m, v, blk in ((NEW, new, "main"), ("ga_e@r0.25_s0.10", ga_e, "ablation")):
                rows.append({"dataset": ds, "method": m, "alpha": 0.99, "run": r,
                             "classifier": "xgb", "block": blk, **v})
    df = pd.DataFrame(rows).sample(frac=1, random_state=3)  # shuffled: pairing is by run
    main_df, abl_df = df[df.block == "main"], df[df.block == "ablation"]
    comp = compare.vs_other(main_df, abl_df, NEW, "ga_e@r0.25_s0.10")
    assert list(comp.columns[:8]) == compare.COMPARISON_COLUMNS
    assert len(comp) == 4 and set(comp.endpoint) == {"mcc", "n_selected"}
    p_exact = 2 / 2 ** runs
    for ds in ("tan2018", "uci_phish"):
        sub = comp[comp.dataset == ds].set_index("endpoint")
        assert list(sub.p_holm) == pytest.approx(list(stats_holm(sub.p)))
        assert (sub.n == runs).all()
    t = comp[comp.dataset == "tan2018"].set_index("endpoint")
    assert t.loc["mcc", "sign"] == 1 and t.loc["n_selected", "sign"] == -1
    assert t.loc["mcc", "p"] == pytest.approx(p_exact)
    assert t.loc["mcc", "p_holm"] == pytest.approx(2 * p_exact)  # Holm over 2, not 11
    u = comp[comp.dataset == "uci_phish"].set_index("endpoint")
    assert u.loc["n_selected", "sign"] == 1 and u.loc["n_selected", "a12"] == 1.0
    assert u.loc["mcc", "p_holm"] >= 0.05
    tex = tables.ga_e_table(comp, NEW, "ga_e@r0.25_s0.10")
    assert "Holm" in tex and "GA-E ($\\rho$=0.25, $s$=0.10)" in tex
    body = _body_rows(tex)
    assert [r[0] for r in body] == ["UCI-Phish", "Tan-2018"]


def stats_holm(p):
    from phishfs.analysis.stats import holm
    return holm(list(p))


# --- phase 2: CLI over records ------------------------------------------------------------

P2_ABL = ["so_e2@r0.25", "so_e@r0.25_s0.10", "ga_e@r0.25_s0.10"]


def _p2_record(df_row, block, feats):
    D = len(feats)
    n = int(min(D, max(1, round(df_row["n_selected"]))))
    mask = [1] * n + [0] * (D - n)
    metrics = {k: float(df_row["mcc"]) for k in ("acc", "precision", "recall", "f1", "mcc",
                                                  "auc")}
    metrics.update(fpr=0.01, fnr=0.01, train_time_s=0.1, infer_ms_per_1k=0.1)
    return {"dataset": df_row["dataset"], "method": df_row["method"], "run": int(df_row["run"]),
            "block": block, "alpha": 0.99, "seed_split": 1, "seed_opt": 2, "test_idx_hash": "h",
            "n_nan_imputed": 0, "n_features_total": D, "mask": mask, "feature_names": feats,
            "n_selected": n, "fitness": 0.1, "err": 0.05, "n_evals": 100, "fs_time_s": 1.0,
            "history": [[20, 0.2], [100, 0.1]], "improvements": [[1, 0.3], [42, 0.1]],
            "downstream": {"xgb": metrics}, "config_hash": "c", "git_hash": "g",
            "git_dirty": False}


@pytest.fixture(scope="module")
def p2_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("p2")
    feats = [f"f{i}" for i in range(45)]
    df = _p2_df()
    df = df[df.dataset.isin(["tan2018", "uci_phish"]) & (df.run <= 6)]
    for _, row in df.iterrows():
        _write(root, _p2_record(row, "main", feats))
    for _, row in _p2_block(P2_ABL, runs=6).iterrows():
        _write(root, _p2_record(row, "ablation", feats))
    cfg = root / "p2.yaml"
    cfg.write_text(yaml.safe_dump({
        "data_dir": str(root / "no_data"), "datasets": ["tan2018", "uci_phish"],
        "main_methods": P2_MAIN, "reference_method": NEW, "ablation_methods": P2_ABL,
        "sweep_methods": [NEW, "so_plain"], "classifiers": ["xgb"]}))
    return root, cfg


def test_cli_phase2_outputs(p2_results, capsys):
    root, cfg = p2_results
    assert main(["--results", str(root), "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    t = root / "tables"
    res = json.loads((t / "success_criterion.json").read_text())
    assert res["reference"] == NEW and res["datasets"] == ["uci_phish", "tan2018"]
    assert set(res) >= {"per_dataset", "c1_all", "c2_count", "c2p_count", "overall",
                        "preregistration"}
    assert res["per_dataset"]["tan2018"]["best_baseline"] == "ga"
    assert "Proposed (SO-E23)" in (t / "success_criterion.tex").read_text()
    rows = _body_rows((t / "e_ablation.tex").read_text())
    assert rows[0][0] == "UCI-Phish" and rows[6][0] == "Tan-2018"
    uci = {r[1]: r for r in rows[:6]}  # no ablation-block records on UCI: shown as --
    assert uci["SO-E2 ($\\rho$=0.25)"][2:] == ["--"] * 5
    assert uci["BSO"][2] != "--"
    assert "so_e2@r0.25 (ablation block) missing on uci_phish" in out
    assert [r[1] for r in rows[6:]] == ["BSO", "SO-E2 ($\\rho$=0.25)",
                                        "SO-E ($\\rho$=0.25, $s$=0.10)", "Proposed (SO-E23)",
                                        "GA", "GA-E ($\\rho$=0.25, $s$=0.10)"]
    assert (t / "ga_e_comparison.tex").is_file()
    assert not (t / "ablation.tex").exists() and "skipping ablation.tex" in out


def test_cli_phase2_mismatched_ablation_params_skip(p2_results, tmp_path, capsys):
    root, cfg = p2_results
    dst = _copy_results(root, tmp_path)
    shutil.rmtree(dst / "tables", ignore_errors=True)
    raw = yaml.safe_load(cfg.read_text())
    raw["ablation_methods"] = ["so_e2@r0.10", "so_e@r0.25_s0.10", "ga_e@r0.25_s0.10"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    assert main(["--results", str(dst), "--config", str(bad)]) == 0
    out = capsys.readouterr().out
    assert "ERROR" in out and "so_e2@r0.10" in out
    assert (dst / "tables" / "success_criterion.json").is_file()
    assert not (dst / "tables" / "e_ablation.tex").exists()
    assert not (dst / "tables" / "ga_e_comparison.tex").exists()


def test_cli_phase1_skips_phase2_outputs(fake_results, capsys):
    root, _ = fake_results
    assert main(["--results", str(root)]) == 0
    out = capsys.readouterr().out
    assert (root / "tables" / "ablation.tex").is_file()
    for name in ("success_criterion", "e_ablation", "ga_e_comparison"):
        assert not (root / "tables" / f"{name}.tex").exists()
        assert f"skipping {name}" in out
