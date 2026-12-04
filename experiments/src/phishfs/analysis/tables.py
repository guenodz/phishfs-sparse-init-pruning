"""Booktabs LaTeX tables built from raw run records (no raw data needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from phishfs.analysis.common import (DATASET_ORDER, DEFAULT_MAIN_METHODS, DEFAULT_REFERENCE,
                                     dataset_label, escape_tex, fmt, method_label, order, pm,
                                     tex_table)
from phishfs.analysis.compare import evals_to_best, primary_rows
from phishfs.analysis.stability import mean_pairwise_jaccard, nogueira
from phishfs.methods import parse_method

_ENDPOINT = {  # endpoint -> (decimals, higher is better, caption, marker sentence, label)
    "mcc": (4, True,
            "Test MCC with XGBoost (primary endpoint), mean $\\pm$ std over {runs} runs. "
            "Bold: best mean per dataset (ties all bold).",
            " $^{{+}}$/$^{{-}}$: {ref} is "
            "significantly better/worse than this method (two-sided Wilcoxon signed-rank "
            "test paired by run, Holm-adjusted over the comparisons of {ref} with the other "
            "methods within the dataset, $p<0.05$; direction from the signed-rank "
            "statistic, $W^{{+}}$ vs $W^{{-}}$).", "tab:main_mcc_xgb"),
    "n_selected": (1, False,
                   "Number of selected features (co-primary endpoint; lower is better), "
                   "mean $\\pm$ std over {runs} runs. Bold: fewest features per dataset "
                   "(ties all bold).",
                   " $^{{+}}$/$^{{-}}$: {ref} selects significantly fewer/more "
                   "features than this method (two-sided Wilcoxon signed-rank test paired by "
                   "run, Holm-adjusted over the comparisons of {ref} with the other methods "
                   "within the dataset, $p<0.05$; direction from the signed-rank statistic, "
                   "$W^{{+}}$ vs $W^{{-}}$).", "tab:n_features"),
}
_SECONDARY_COLS = [("acc", "Acc"), ("f1", "F1"), ("mcc", "MCC"), ("auc", "AUC"), ("fpr", "FPR")]
_CLF_NAMES = {"xgb": "XGBoost", "dnn": "the DNN", "rf": "random forest",
              "svm": "the RBF SVM", "lr": "logistic regression"}


def _datasets(df) -> list[str]:
    return order(df["dataset"].unique(), DATASET_ORDER)


def _runs_text(df) -> str:
    counts = df.groupby(["dataset", "method"])["run"].nunique()
    lo, hi = int(counts.min()), int(counts.max())
    return str(lo) if lo == hi else f"{lo}--{hi}"


def _fmt_p(p) -> str:
    if p is None or np.isnan(p):
        return "--"
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def endpoint_table(df: pd.DataFrame, comp: pd.DataFrame, endpoint: str, main_methods=None,
                   reference=DEFAULT_REFERENCE) -> str:
    """Methods x datasets, mean +- std, best mean bold, Holm-significance markers vs the
    reference (no markers, and no marker sentence in the caption, when reference is None)."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    nd, higher, caption, marker_note, label = _ENDPOINT[endpoint]
    ref = "" if reference is None else method_label(reference, tex=True, reference=reference)
    caption += marker_note if reference is not None else ""
    df = primary_rows(df)
    df = df[df["method"].isin(main_methods)]
    datasets = _datasets(df)
    methods = order(df["method"].unique(), main_methods)
    stats = df.groupby(["dataset", "method"])[endpoint].agg(["mean", "std"])  # NaN-skipping
    sig = {(r.dataset, r.method): r for r in comp[comp["endpoint"] == endpoint].itertuples()}
    best = {}
    for ds in datasets:
        means = stats.loc[ds, "mean"].dropna().round(nd)
        if len(means):
            best[ds] = means.max() if higher else means.min()
    rows = []
    for m in methods:
        row = [method_label(m, tex=True, reference=reference)]
        for ds in datasets:
            if (ds, m) not in stats.index or np.isnan(stats.loc[(ds, m), "mean"]):
                row.append("--")
                continue
            mean, std = stats.loc[(ds, m), "mean"], stats.loc[(ds, m), "std"]
            cell = fmt(mean, nd)
            if round(mean, nd) == best.get(ds):
                cell = f"\\textbf{{{cell}}}"
            if not np.isnan(std):
                cell += f" $\\pm$ {fmt(std, nd)}"
            r = sig.get((ds, m))
            if r is not None and r.p_holm < 0.05 and r.sign != 0:
                cell += "$^{+}$" if r.sign > 0 else "$^{-}$"
            row.append(cell)
        rows.append(row)
    header = ["Method"] + [dataset_label(d, tex=True) for d in datasets]
    return tex_table(caption.format(runs=_runs_text(df), ref=ref), label, "l" + "c" * len(datasets),
                     header, rows, wide=True)


def wilcoxon_table(comp: pd.DataFrame, main_methods=None, reference=DEFAULT_REFERENCE) -> str:
    """One row per dataset x method: n pairs and (p, Holm p, A12) for both endpoints."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    ref = method_label(reference, tex=True, reference=reference)
    wide = comp.pivot_table(index=["dataset", "method"], columns="endpoint",
                            values=["n", "p", "p_holm", "a12"], aggfunc="first", dropna=False)
    rows, breaks = [], set()
    for ds in order(comp["dataset"].unique(), DATASET_ORDER):
        breaks.add(len(rows))
        sub = comp[comp["dataset"] == ds]
        for m in order(sub["method"].unique(), main_methods):
            r = wide.loc[(ds, m)]
            row = [dataset_label(ds, tex=True), method_label(m, tex=True, reference=reference)]
            for ep in ("mcc", "n_selected"):
                row += [str(int(r[("n", ep)])), _fmt_p(r[("p", ep)]), _fmt_p(r[("p_holm", ep)]),
                        fmt(r[("a12", ep)], 4)]
            rows.append(row)
    pre = [r" & & \multicolumn{4}{c}{Test MCC (XGBoost)} & "
           r"\multicolumn{4}{c}{Selected features} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}"]
    header = ["Dataset", "Method"] + ["$n$", "$p$", "$p_{\\mathrm{Holm}}$",
                                      "$\\hat{A}_{12}$"] * 2
    caption = (f"{ref} vs each method: two-sided Wilcoxon signed-rank tests paired by run "
               "($n$ = runs with both values). $p_{\\mathrm{Holm}}$: Holm-adjusted within one "
               "family per dataset and endpoint. $\\hat{A}_{12}$ (Vargha--Delaney): "
               f"probability that {ref} is better, i.e.\\ has the higher MCC or selects fewer "
               "features (0.5 = no difference); it is the unpaired measure, computed on the "
               "paired subset.")
    return tex_table(caption, "tab:wilcoxon_holm", "llrcccrccc", header, rows, wide=True,
                     midrules_before=breaks, pre_header=pre)


def secondary_table(df: pd.DataFrame, clf: str, main_methods=None,
                    reference=DEFAULT_REFERENCE) -> str:
    """Descriptive mean +- std of the secondary metrics for one classifier (no tests)."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    sub = df[(df["classifier"] == clf) & df["method"].isin(main_methods)]
    cols = list(_SECONDARY_COLS) + ([("fitness", "Fitness")] if clf == "xgb" else [])
    stats = sub.groupby(["dataset", "method"])[[c for c, _ in cols]].agg(["mean", "std"])
    rows, breaks = [], set()
    for ds in _datasets(sub):
        breaks.add(len(rows))
        for i, m in enumerate(order(sub[sub["dataset"] == ds]["method"].unique(), main_methods)):
            s = stats.loc[(ds, m)]
            rows.append([dataset_label(ds, tex=True) if i == 0 else "",
                         method_label(m, tex=True, reference=reference)]
                        + [pm(s[(c, "mean")], s[(c, "std")], 4) for c, _ in cols])
    caption = (f"Secondary metrics with {_CLF_NAMES[clf]} on the test split, mean $\\pm$ std "
               f"over {_runs_text(sub)} runs. Descriptive only: no significance tests.")
    return tex_table(caption, f"tab:secondary_{clf}", "ll" + "c" * len(cols),
                     ["Dataset", "Method"] + [h for _, h in cols], rows, wide=True,
                     midrules_before=breaks)


ABLATION_ORDER = ["bhho", "bhho_xi", "abhho"]


def ablation_table(df: pd.DataFrame, histories: dict, alpha: float,
                   reference=DEFAULT_REFERENCE) -> str:
    """BHHO, BHHO+xi (ablation block) and ABHHO at the main alpha, XGB downstream.

    ``histories`` maps (dataset, method, alpha) to record-likes (see load.load_progress);
    "evals to best" is the exact evaluation count when they carry ``improvements``.
    """
    df = primary_rows(df)
    df = df[df["method"].isin(ABLATION_ORDER) & np.isclose(df["alpha"], alpha)]
    rows, breaks = [], set()
    used = [r for (ds, m, a), rs in histories.items()
            if m in ABLATION_ORDER and np.isclose(a, alpha) for r in rs]
    exact = bool(used) and all(isinstance(r, dict) and r.get("improvements") for r in used)
    for ds in _datasets(df):
        breaks.add(len(rows))
        present = order(df[df["dataset"] == ds]["method"].unique(), ABLATION_ORDER)
        for i, m in enumerate(present):
            s = df[(df["dataset"] == ds) & (df["method"] == m)]
            etb = np.array([evals_to_best(h) for h in histories.get((ds, m, alpha), [])], float)
            rows.append([dataset_label(ds, tex=True) if i == 0 else "",
                         method_label(m, tex=True, reference=reference),
                         pm(s["fitness"].mean(), s["fitness"].std(), 4),
                         pm(s["n_selected"].mean(), s["n_selected"].std(), 1),
                         pm(s["mcc"].mean(), s["mcc"].std(), 4),
                         pm(s["f1"].mean(), s["f1"].std(), 4),
                         pm(etb.mean(), etb.std(ddof=1), 1) if len(etb) > 1
                         else (fmt(float(etb[0]), 1) if len(etb) else "--")])
    source = ("exact evaluation count from the improvement log" if exact
              else "from the logged history, quantised to the logging interval")
    caption = (f"ABHHO ablation at $\\alpha={alpha:g}$: BHHO, BHHO with the oscillation term "
               "$\\xi$ only, and ABHHO ($\\xi$ plus stagnation feedback $\\gamma$). Final "
               "fitness, selected features, test MCC and F1 with XGBoost and evaluations to reach the "
               f"final best fitness ({source}), mean $\\pm$ std over "
               f"{_runs_text(df)} runs.")
    header = ["Dataset", "Variant", "Fitness", "Features", "MCC (XGB)", "F1 (XGB)",
              "Evals to best"]
    return tex_table(caption, "tab:ablation", "llccccc", header, rows, wide=True,
                     midrules_before=breaks)


def e_ablation_methods(reference: str, ablation_methods) -> list[tuple[str, str]]:
    """(method, block) rows of the E-ablation: ``<core>_plain`` (main), the ablation methods in
    config order (ablation) except ga_e, the reference and ``ga`` (main), then the ga_e ids
    (ablation). ValueError unless the reference is an enhanced core id."""
    core, _, variant = parse_method(reference).base.partition("_")
    if core == "ga" or variant not in ("e", "e23"):
        raise ValueError(f"E-ablation needs an enhanced-core reference, got {reference!r}")
    abl = list(dict.fromkeys(ablation_methods))
    is_ga_e = [parse_method(m).base == "ga_e" for m in abl]
    return ([(f"{core}_plain", "main")]
            + [(m, "ablation") for m, g in zip(abl, is_ga_e) if not g]
            + [(reference, "main"), ("ga", "main")]
            + [(m, "ablation") for m, g in zip(abl, is_ga_e) if g])


def ablation_param_mismatches(reference: str, ablation_methods) -> list[str]:
    """Ablation ids whose rho (and s, where the id has one) differ from the reference's."""
    ref = parse_method(reference)
    bad = []
    for m in ablation_methods:
        spec = parse_method(m)
        if (spec.rho is not None and spec.rho != ref.rho) or (
                spec.s is not None and spec.s != ref.s):
            bad.append(m)
    return bad


def e_ablation_table(main_df: pd.DataFrame, abl_df: pd.DataFrame, progress_main: dict,
                     progress_abl: dict, alpha: float, reference: str, ablation_methods) -> str:
    """The enhancement ablation at the main alpha, XGB downstream: rows from
    e_ablation_methods, each read from its own block (main or ablation) only, so a method id
    present in both blocks is never mixed. ``progress_*`` are load.load_progress dicts of the
    two blocks (evals to best: exact from the improvement log when every record has one).
    A configured row without records on a dataset is shown as "--" (and a note is printed)."""
    spec = e_ablation_methods(reference, ablation_methods)
    frames = {"main": primary_rows(main_df), "ablation": primary_rows(abl_df)}
    frames = {k: v[np.isclose(v["alpha"], alpha)] for k, v in frames.items()}
    progress = {"main": progress_main, "ablation": progress_abl}
    present = {(blk, ds, m) for blk, f in frames.items()
               for ds, m in zip(f["dataset"], f["method"])}
    datasets = order({ds for blk, ds, m in present if (m, blk) in spec}, DATASET_ORDER)
    rows, breaks, used = [], set(), []
    for ds in datasets:
        breaks.add(len(rows))
        first = True
        for m, blk in spec:
            label = method_label(m, tex=True, reference=reference)
            if (blk, ds, m) not in present:
                print(f"note: e_ablation: {m} ({blk} block) missing on {ds}; shown as --")
                rows.append([dataset_label(ds, tex=True) if first else "", label]
                            + ["--"] * 5)
                first = False
                continue
            f = frames[blk]
            s = f[(f["dataset"] == ds) & (f["method"] == m)]
            recs = progress[blk].get((ds, m, alpha), [])
            used += recs
            etb = np.array([evals_to_best(h) for h in recs], float)
            rows.append([dataset_label(ds, tex=True) if first else "", label,
                         pm(s["mcc"].mean(), s["mcc"].std(), 4),
                         pm(s["f1"].mean(), s["f1"].std(), 4),
                         pm(s["n_selected"].mean(), s["n_selected"].std(), 1),
                         pm(s["fitness"].mean(), s["fitness"].std(), 4),
                         pm(etb.mean(), etb.std(ddof=1), 1) if len(etb) > 1
                         else (fmt(float(etb[0]), 1) if len(etb) else "--")])
            first = False
    exact = bool(used) and all(isinstance(r, dict) and r.get("improvements") for r in used)
    source = ("exact evaluation count from the improvement log" if exact
              else "from the logged history, quantised to the logging interval")
    ref = method_label(reference, tex=True, reference=reference)
    runs = _runs_text(pd.concat([frames[b][frames[b]["method"].isin(
        [m for m, bb in spec if bb == b])] for b in frames]))
    caption = (f"Enhancement ablation at $\\alpha={alpha:g}$ (XGBoost downstream): the plain "
               "binary core, the ablation variants, " + ref + ", GA and GA with E2+E3 (GA-E, "
               "same $\\rho$ and $s$ as the selected configuration, not tuned for GA). Plain "
               "core, " + ref + " and GA come from the main block, the other rows from the "
               "ablation block (same datasets and test splits, paired by run). Test MCC and F1, "
               "selected features, final fitness and evaluations to reach the final best fitness "
               f"({source}), mean $\\pm$ std over {runs} runs.")
    header = ["Dataset", "Variant", "MCC (XGB)", "F1 (XGB)", "Features", "Fitness",
              "Evals to best"]
    return tex_table(caption, "tab:e_ablation", "llccccc", header, rows, wide=True,
                     midrules_before=breaks)


def ga_e_table(comp: pd.DataFrame, reference: str, other: str) -> str:
    """compare.vs_other result: one row per dataset with means, p, Holm p (over the 2
    endpoints), A12 and direction for MCC and for the number of selected features."""
    ref = method_label(reference, tex=True, reference=reference)
    oth = method_label(other, tex=True, reference=reference)
    rows = []
    for ds in order(comp["dataset"].unique(), DATASET_ORDER):
        row = [dataset_label(ds, tex=True)]
        for ep, nd, words in (("mcc", 4, ("better", "worse")),
                              ("n_selected", 1, ("fewer", "more"))):
            r = comp[(comp["dataset"] == ds) & (comp["endpoint"] == ep)].iloc[0]
            direction = words[0] if r.sign > 0 else words[1] if r.sign < 0 else "tie"
            row += [str(int(r.n)), fmt(r.ref_mean, nd), fmt(r.other_mean, nd),
                    _fmt_p(r.p_holm), fmt(r.a12, 4), direction]
        rows.append(row)
    pre = [r" & \multicolumn{6}{c}{Test MCC (XGBoost)} & "
           r"\multicolumn{6}{c}{Selected features} \\",
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}"]
    sub = ["$n$", ref, oth, "$p_{\\mathrm{Holm}}$", "$\\hat{A}_{12}$", "Dir."]
    caption = (f"{ref} vs {oth} (GA with the same E2+E3 enhancements and settings; reported "
               "whatever the outcome): two-sided Wilcoxon signed-rank tests paired by run ($n$ = "
               "runs with both values) on test MCC with XGBoost and on the number of selected "
               "features, Holm-adjusted over these 2 endpoints within each dataset. Means over "
               f"the paired runs. $\\hat{{A}}_{{12}}$: probability that {ref} is better (higher "
               "MCC, or fewer features). Dir.: direction for " + ref + " from the signed-rank "
               "statistic ($W^{+}$ vs $W^{-}$).")
    return tex_table(caption, "tab:ga_e_comparison", "l" + "rccccl" * 2, ["Dataset"] + sub * 2,
                     rows, wide=True, pre_header=pre)


def stability_table(masks: dict, alpha: float, main_methods=None,
                    reference=DEFAULT_REFERENCE) -> str:
    """Nogueira Phi with its bootstrap CI and mean pairwise Jaccard per dataset x method."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    keys = [k for k in masks if np.isclose(k[2], alpha) and k[1] in main_methods]
    rows, breaks = [], set()
    for ds in order({k[0] for k in keys}, DATASET_ORDER):
        breaks.add(len(rows))
        for i, m in enumerate(order({k[1] for k in keys if k[0] == ds}, main_methods)):
            mk = masks[(ds, m, alpha)]
            if len(mk) >= 2:
                phi, lo, hi = nogueira(mk)
                cells = [fmt(phi, 4), f"[{fmt(lo, 4)}, {fmt(hi, 4)}]",
                         fmt(mean_pairwise_jaccard(mk), 4)]
            else:
                cells = ["--"] * 3
            rows.append([dataset_label(ds, tex=True) if i == 0 else "",
                         method_label(m, tex=True, reference=reference), *cells])
    caption = ("Feature-selection stability over runs: Nogueira et al.\\ (2018) $\\Phi$ with a "
               "95\\% bootstrap interval (1,000 resamples of runs) and mean pairwise Jaccard "
               "similarity. All selects every feature, so its stability is 1 by construction.")
    return tex_table(caption, "tab:stability", "llccc",
                     ["Dataset", "Method", "$\\Phi$", "95\\% CI", "Jaccard"], rows,
                     midrules_before=breaks)


AGREEMENT_THRESHOLD = 0.5


def feature_agreement_table(masks: dict, feature_names: dict, alpha: float,
                            main_methods=None) -> str:
    """Per dataset: features selected in >= 50% of main runs by every selecting method."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    keys = [k for k in masks if np.isclose(k[2], alpha) and k[1] in main_methods
            and k[1] != "all"]
    rows = []
    for ds in order({k[0] for k in keys}, DATASET_ORDER):
        methods = order({k[1] for k in keys if k[0] == ds}, main_methods)
        ok = np.all([masks[(ds, m, alpha)].mean(axis=0) >= AGREEMENT_THRESHOLD
                     for m in methods], axis=0)
        agreed = [escape_tex(feature_names[ds][j]) for j in np.flatnonzero(ok)]
        rows.append([dataset_label(ds, tex=True), str(len(methods)),
                     ", ".join(agreed) if agreed else "none"])
    caption = ("Features all methods agree on: selected in at least 50\\% of the runs by every "
               "feature-selecting method (All excluded; the second column gives how many "
               "methods that is).")
    return tex_table(caption, "tab:feature_agreement", "lcp{0.7\\textwidth}",
                     ["Dataset", "Methods", "Features selected by all"], rows, wide=True)


def cost_table(df: pd.DataFrame, env: dict | None, main_methods=None,
               reference=DEFAULT_REFERENCE) -> str:
    """Feature-selection wall time and XGB train / inference time per dataset x method."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    df = primary_rows(df)
    df = df[df["method"].isin(main_methods)]
    stats = df.groupby(["dataset", "method"])[["fs_time_s", "train_time_s", "infer_ms_per_1k"]]
    stats = stats.agg(["mean", "std"])
    rows, breaks = [], set()
    for ds in _datasets(df):
        breaks.add(len(rows))
        for i, m in enumerate(order(df[df["dataset"] == ds]["method"].unique(), main_methods)):
            s = stats.loc[(ds, m)]
            rows.append([dataset_label(ds, tex=True) if i == 0 else "",
                         method_label(m, tex=True, reference=reference)]
                        + [pm(s[(c, "mean")], s[(c, "std")], 2)
                           for c in ("fs_time_s", "train_time_s", "infer_ms_per_1k")])
    hw = "this machine"
    if env:
        hw = escape_tex(f"{env.get('cpu', '?')} ({env.get('cpu_count', '?')} logical cores, "
                        f"{env.get('platform', '?')})")
    caption = ("Cost, mean $\\pm$ std over runs: feature-selection wall time (s), XGBoost "
               "training time (s) and inference time (ms per 1,000 test rows), measured in "
               f"single-threaded workers on {hw}.")
    return tex_table(caption, "tab:cost", "llccc",
                     ["Dataset", "Method", "FS time (s)", "XGB train (s)", "XGB infer (ms/1k)"],
                     rows, midrules_before=breaks)


def friedman_table(summary: dict, reference=DEFAULT_REFERENCE) -> str:
    """Average ranks of per-dataset mean primary MCC, with the Friedman test in the caption."""
    ranks = summary["ranks"]
    rows = [[method_label(m, tex=True, reference=reference), fmt(float(ranks[m]), 2)]
            for m in ranks.index]
    if summary["friedman"] is not None:
        stat, p = summary["friedman"]
        ptxt = "p<0.0001" if p < 1e-4 else f"p={p:.4f}"
        test = (f"Friedman $\\chi^2_F={stat:.2f}$, ${ptxt}$ over "
                f"$N={summary['n']}$ datasets and $k={summary['k']}$ methods; Nemenyi critical "
                f"difference $\\mathrm{{CD}}_{{0.05}}={summary['cd']:.2f}$.")
    else:
        test = "Too few datasets or methods for the Friedman test."
    caption = ("Average rank (1 = best) of each method's per-dataset mean test MCC with "
               f"XGBoost. {test} With this few datasets the test has limited power.")
    if summary["dropped"]:
        caption += (" Dropped (a method's mean MCC is undefined): "
                    + ", ".join(dataset_label(d, tex=True) for d in summary["dropped"]) + ".")
    return tex_table(caption, "tab:friedman", "lc", ["Method", "Average rank"], rows)


def sidebyside_table(df: pd.DataFrame, main_methods=None, reference=DEFAULT_REFERENCE) -> str:
    """Mean primary MCC per method on PhiUSIIL with and without URLSimilarityIndex."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    df = primary_rows(df)
    df = df[df["method"].isin(main_methods)]
    means = df.groupby(["method", "dataset"])["mcc"].mean().unstack("dataset")
    rows = []
    for m in order(means.index, main_methods):
        a, b = means.loc[m].get("phiusiil", np.nan), means.loc[m].get("phiusiil_nosim", np.nan)
        rows.append([method_label(m, tex=True, reference=reference), fmt(a, 4), fmt(b, 4),
                     fmt(b - a, 4)])
    caption = ("Mean test MCC with XGBoost on PhiUSIIL with and without the "
               "URLSimilarityIndex feature ($\\Delta$ = without $-$ with).")
    header = ["Method", "PhiUSIIL", "PhiUSIIL (no URLSim)", "$\\Delta$"]
    return tex_table(caption, "tab:phiusiil_sidebyside", "lccc", header, rows)
