"""The pre-registered confirmatory analysis (phase 3, spec sections 5-7), evaluated as written.

For each enhancement pair [plain, enhanced] (``cfg["enhancement_pairs"]``) and each configured
dataset, enhanced is compared with plain on two endpoints, with the XGB rows only (one per run):

* ``n_selected`` (H1): two-sided Wilcoxon signed-rank test paired by run index (runs are e.g.
  101..110; nothing assumes 1..R). H1 holds iff Holm p < 0.05 AND enhanced selects fewer.
* ``mcc_xgb`` (H2): same test on test MCC with XGBoost. H2 holds iff NOT (Holm p < 0.05 AND
  enhanced is worse).

Holm runs over the optimizers (the pairs) within each (dataset, endpoint); an undefined p (NaN)
is excluded from Holm's m. The direction is ``compare.signed_rank_sign`` of enhanced - plain,
with n_selected negated so that larger is better (``compare.paired_test``). All-zero
differences give p = 1 and direction "tie" (H1 False, H2 True).

Missing data fails the cell (conservative): if plain or enhanced has no records on a dataset,
or either endpoint has zero valid (non-NaN) pairs, both H1 and H2 are False there, and the
endpoint without pairs gets p = NaN.

An optimizer succeeds iff H1 and H2 both hold on >= 4 of the configured datasets; the headline
("optimizer-agnostic") holds iff >= 5 optimizers succeed. A configured dataset without records
fails every optimizer there and makes ``complete`` False.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from phishfs.analysis.common import (DATASET_ORDER, DOUBLE_COL_IN, dataset_label, escape_tex,
                                     fmt, method_label, order, pm, tex_table)
from phishfs.analysis.compare import paired_test, primary_rows
from phishfs.analysis.stats import friedman, holm
from phishfs.methods import parse_method

P_THRESHOLD = 0.05
MIN_DATASETS = 4
MIN_OPTIMIZERS = 5
# endpoint name -> (column in load_runs, higher is better)
ENDPOINTS = {"mcc_xgb": ("mcc", True), "n_selected": ("n_selected", False)}
PAIRED_COLUMNS = ["optimizer", "plain", "enhanced", "dataset", "endpoint", "n", "mean_plain",
                  "std_plain", "mean_enh", "std_enh", "p", "p_holm", "sign", "direction",
                  "missing", "flag"]

RULE = (
    "Pre-registered confirmatory rule (spec section 5, fixed before the confirmatory runs; "
    "reported whatever the outcome). For each optimizer o and dataset d, the enhanced variant "
    "of o is compared with plain o by a two-sided Wilcoxon signed-rank test paired by run, on "
    "the number of selected features and on test MCC with XGBoost; the p-values are "
    "Holm-corrected across the {n_opt} optimizers within each (dataset, endpoint). "
    "H1 (fewer features): enhanced o selects significantly fewer features than plain o "
    "(Holm-adjusted p < 0.05 and direction fewer). H2 (no MCC loss): enhanced o is not "
    "significantly worse than plain o on XGBoost test MCC (NOT (Holm-adjusted p < 0.05 and "
    "direction worse)). The enhancement succeeds for optimizer o if H1 and H2 both hold on at "
    "least {min_ds} of the {n_ds} datasets. Headline claim (optimizer-agnostic): the "
    "enhancement succeeds for at least {min_opt} of the {n_opt} optimizers. Missing data fails "
    "the affected cell.")


def optimizer_name(plain: str) -> str:
    """The optimizer of a plain id: its core (ga, bpso, bgwo, dbo_plain -> dbo, ...)."""
    return parse_method(plain).base.partition("_")[0]


def _direction(sign: int, endpoint: str) -> str:
    better, worse = ("better", "worse") if endpoint == "mcc_xgb" else ("fewer", "more")
    return better if sign > 0 else worse if sign < 0 else "tie"


def _mean_std(x: np.ndarray) -> tuple[float, float]:
    if not len(x):
        return float("nan"), float("nan")
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def paired_enhancement(df: pd.DataFrame, pairs, datasets) -> pd.DataFrame:
    """One row per (optimizer, dataset, endpoint) for every pair and configured dataset.

    ``df``: load_runs rows of one alpha (all classifiers; the XGB rows are used). Means and
    stds are over the valid pairs. ``flag`` is H1 on n_selected rows and H2 on mcc_xgb rows.
    """
    opts = [optimizer_name(plain) for plain, _ in pairs]
    dups = sorted({o for o in opts if opts.count(o) > 1})
    if dups:
        raise ValueError(f"enhancement_pairs: duplicate optimizer keys {dups} (one pair per "
                         "optimizer; the optimizer key is the plain id's core)")
    df = primary_rows(df)
    ids = {m for pair in pairs for m in pair}
    sel = df[df["method"].isin(ids)]
    dup = sel[sel.duplicated(["dataset", "method", "run"], keep=False)]
    if not dup.empty:
        bad = sorted(set(zip(dup["dataset"], dup["method"], dup["run"].astype(int))))
        raise ValueError(f"more than one XGB row per (dataset, method, run): {bad[:5]}"
                         + (" ..." if len(bad) > 5 else ""))
    rows = []
    for ds in order(set(datasets), DATASET_ORDER):
        sub = df[df["dataset"] == ds]
        for endpoint, (col, higher) in ENDPOINTS.items():
            block = []
            for plain, enh in pairs:
                p_rows, e_rows = sub[sub["method"] == plain], sub[sub["method"] == enh]
                res = paired_test(e_rows, p_rows, col, higher)  # enhanced is the "reference"
                pair = e_rows[["run", col]].merge(p_rows[["run", col]], on="run",
                                                  suffixes=("_e", "_p")).dropna()
                mp, sp = _mean_std(pair[f"{col}_p"].to_numpy(float))
                me, se = _mean_std(pair[f"{col}_e"].to_numpy(float))
                missing = p_rows.empty or e_rows.empty or res["n"] == 0
                block.append({
                    "optimizer": optimizer_name(plain), "plain": plain, "enhanced": enh,
                    "dataset": ds, "endpoint": endpoint, "n": int(res["n"]),
                    "mean_plain": mp, "std_plain": sp, "mean_enh": me, "std_enh": se,
                    "p": float("nan") if missing else float(res["p"]),
                    "sign": int(res["sign"]),
                    "direction": "missing" if missing else _direction(res["sign"], endpoint),
                    "missing": bool(missing)})
            for b, pa in zip(block, holm([b["p"] for b in block])):
                b["p_holm"] = float(pa)
            rows += block
    out = pd.DataFrame(rows, columns=[c for c in PAIRED_COLUMNS if c != "flag"])
    if out.empty:
        return pd.DataFrame(columns=PAIRED_COLUMNS)
    sig = out["p_holm"].lt(P_THRESHOLD)  # NaN -> False
    h1 = sig & (out["sign"] > 0)
    h2 = ~(sig & (out["sign"] < 0))
    out["flag"] = np.where(out["endpoint"] == "n_selected", h1, h2)
    # a missing member or an endpoint without pairs fails both flags of that (optimizer, ds)
    bad = out.groupby(["optimizer", "dataset"])["missing"].transform("any")
    out["flag"] = out["flag"].astype(bool) & ~bad
    return out[PAIRED_COLUMNS].reset_index(drop=True)


def _num(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def _endpoint_dict(r) -> dict:
    return {"n": int(r.n), "mean_plain": _num(r.mean_plain), "std_plain": _num(r.std_plain),
            "mean_enh": _num(r.mean_enh), "std_enh": _num(r.std_enh), "p": _num(r.p),
            "p_holm": _num(r.p_holm), "sign": int(r.sign), "direction": r.direction,
            "missing": bool(r.missing), "flag": bool(r.flag)}


def confirmatory_success(paired: pd.DataFrame, datasets, min_datasets: int = MIN_DATASETS,
                         min_optimizers: int = MIN_OPTIMIZERS, runs: int | None = None) -> dict:
    """The success rule on paired_enhancement's rows; a JSON-safe dict (see module docstring).

    ``datasets``: the configured datasets (cfg["datasets"]). A cell (optimizer, dataset)
    succeeds iff its rows exist, neither is missing, and H1 and H2 both hold. ``runs``: the
    configured R; a non-missing cell with fewer than R valid pairs on either endpoint is still
    tested on the pairs it has (not failed) but is marked ``short``, listed per endpoint in
    ``short_cells``, and makes ``complete`` False.
    """
    datasets = order(set(datasets), DATASET_ORDER)
    opts = list(dict.fromkeys(paired["optimizer"]))
    observed = set(paired.loc[~paired["missing"].astype(bool), "dataset"])
    out_opts, missing_cells, short_cells = {}, [], []
    for o in opts:
        po = paired[paired["optimizer"] == o]
        plain = po["plain"].iloc[0]
        per = {}
        for ds in datasets:
            cell = po[po["dataset"] == ds].set_index("endpoint")
            if set(cell.index) != set(ENDPOINTS):
                d = {"h1": False, "h2": False, "success": False, "missing": True,
                     "short": False, "n_selected": None, "mcc_xgb": None}
            else:
                f, m = cell.loc["n_selected"], cell.loc["mcc_xgb"]
                miss = bool(f.missing or m.missing)
                h1, h2 = bool(f.flag) and not miss, bool(m.flag) and not miss
                short = [] if miss or runs is None else [
                    {"optimizer": o, "dataset": ds, "endpoint": ep, "n": int(r.n)}
                    for ep, r in (("mcc_xgb", m), ("n_selected", f)) if int(r.n) < runs]
                short_cells += short
                d = {"h1": h1, "h2": h2, "success": h1 and h2, "missing": miss,
                     "short": bool(short),
                     "n_selected": _endpoint_dict(f), "mcc_xgb": _endpoint_dict(m)}
            if d["missing"]:
                missing_cells.append({"optimizer": o, "dataset": ds})
            per[ds] = d
        n_ok = sum(per[ds]["success"] for ds in datasets)
        out_opts[o] = {"plain": plain, "enhanced": po["enhanced"].iloc[0],
                       "label": method_label(plain), "per_dataset": per,
                       "n_datasets_succeeding": int(n_ok),
                       "success": bool(n_ok >= min_datasets)}
    n_succ = sum(v["success"] for v in out_opts.values())
    ds_missing = [ds for ds in datasets if ds not in observed]
    return {
        "datasets": datasets, "optimizers": out_opts, "p_threshold": P_THRESHOLD,
        "min_datasets": min_datasets, "min_optimizers": min_optimizers,
        "n_optimizers_succeeding": int(n_succ),
        "headline": bool(n_succ >= min_optimizers),
        "complete": bool(datasets) and bool(opts) and not missing_cells and not short_cells,
        "runs": runs, "datasets_missing": ds_missing, "missing_cells": missing_cells,
        "short_cells": short_cells,
        "rule": RULE.format(n_opt=len(opts), n_ds=len(datasets), min_ds=min_datasets,
                            min_opt=min_optimizers),
    }


# --- LaTeX tables ---------------------------------------------------------------------------

def _yes(b) -> str:
    return "yes" if b else "no"


def _p(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def _rule_tex(rule: str) -> str:
    return escape_tex(rule).replace("<", "$<$")


def paired_table(paired: pd.DataFrame) -> str:
    """Per dataset x optimizer: plain vs enhanced MCC and features, Holm p, direction, H1/H2."""
    rows, breaks = [], set()
    for ds in order(set(paired["dataset"]), DATASET_ORDER):
        breaks.add(len(rows))
        sub = paired[paired["dataset"] == ds]
        for o in dict.fromkeys(sub["optimizer"]):
            c = sub[sub["optimizer"] == o].set_index("endpoint")
            m, f = c.loc["mcc_xgb"], c.loc["n_selected"]
            rows.append([dataset_label(ds, tex=True), method_label(m.plain, tex=True),
                         pm(m.mean_plain, m.std_plain, 4), pm(m.mean_enh, m.std_enh, 4),
                         _p(m.p_holm), m.direction, _yes(m.flag),
                         pm(f.mean_plain, f.std_plain, 1), pm(f.mean_enh, f.std_enh, 1),
                         _p(f.p_holm), f.direction, _yes(f.flag)])
    caption = ("Plain vs enhanced (E2$'$+E3$'$, $\\rho$=0.25, $s$=0.10) per optimizer and "
               "dataset, mean $\\pm$ std over the runs paired by run index. $p_{\\mathrm{Holm}}$: "
               "two-sided Wilcoxon signed-rank test, Holm-adjusted across the optimizers within "
               "each (dataset, endpoint); direction of the enhanced variant from the signed-rank "
               "statistic. H2: not significantly worse on XGBoost MCC; H1: significantly fewer "
               "features. ``missing'': no valid pairs (the cell fails).")
    header = ["Dataset", "Optimizer", "MCC plain", "MCC enh.", "$p_{\\mathrm{Holm}}$", "Dir.",
              "H2", "Feat. plain", "Feat. enh.", "$p_{\\mathrm{Holm}}$", "Dir.", "H1"]
    return tex_table(caption, "tab:paired_enhancement", "llcccccccccc", header, rows,
                     wide=True, size="\\scriptsize", midrules_before=breaks)


def success_table(res: dict) -> str:
    """One row per optimizer (H1/H2 per dataset, count, success) plus the headline row; the
    caption states the pre-registered rule verbatim."""
    ds_list = res["datasets"]
    rows = []
    for o, v in res["optimizers"].items():
        cells = []
        for ds in ds_list:
            d = v["per_dataset"][ds]
            cells.append("missing" if d["missing"] else
                         f"{'Y' if d['h1'] else 'N'}/{'Y' if d['h2'] else 'N'}"
                         + ("$^{*}$" if d.get("short") else ""))
        rows.append([method_label(v["plain"], tex=True), *cells,
                     f"{v['n_datasets_succeeding']}/{len(ds_list)}", _yes(v["success"])])
    n_opt = len(res["optimizers"])
    rows.append([f"Headline: {res['n_optimizers_succeeding']}/{n_opt} optimizers succeed "
                 f"(need {res['min_optimizers']})", *[""] * len(ds_list), "",
                 _yes(res["headline"])])
    caption = (_rule_tex(res["rule"]) + " Cells: H1/H2 (Y = holds, N = does not); "
               "``missing'': no valid pairs, the cell fails. "
               f"Headline verdict: {'SUCCESS' if res['headline'] else 'NOT MET'}.")
    if res.get("short_cells"):
        caption += (f" $^{{*}}$: tested on fewer than {res['runs']} valid run pairs (the cell is "
                    "tested on the pairs it has and is not failed; results are incomplete).")
    if not res["complete"]:
        caption += " Results are incomplete (missing cells count as failures)."
    header = ["Optimizer", *[dataset_label(ds, tex=True) for ds in ds_list],
              "H1$\\wedge$H2", "Success"]
    return tex_table(caption, "tab:confirmatory_success", "l" + "c" * (len(ds_list) + 2),
                     header, rows, wide=True, midrules_before={len(rows) - 1})


def _rank_block(table: pd.DataFrame, higher: bool):
    """(average ranks, friedman (stat, p) or None, n datasets, dropped datasets)."""
    dropped = [ds for ds in table.index if table.loc[ds].isna().any()]
    table = table.drop(index=dropped)
    n, k = table.shape
    if not n:
        return pd.Series(np.nan, index=table.columns), None, 0, dropped
    vals = table.to_numpy(float)
    ranks = np.vstack([rankdata(-row if higher else row, method="average") for row in vals])
    fr = None
    if n >= 2 and k >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-tied rows: statistic NaN
            stat, p = friedman(table if higher else -table)
        if math.isfinite(stat) and math.isfinite(p):
            fr = (stat, p)
    return pd.Series(ranks.mean(axis=0), index=table.columns), fr, n, dropped


def enhanced_ranks_table(df: pd.DataFrame, pairs, datasets=None) -> str:
    """Descriptive (spec 5, secondary): average ranks and the Friedman test among the enhanced
    ids on per-dataset mean XGB MCC (higher = rank 1) and mean n_selected (fewer = rank 1).
    ``datasets``: only these (cfg["datasets"]) are ranked; None = every dataset in df."""
    enhanced = [e for _, e in pairs]
    df = primary_rows(df)
    if datasets is not None:
        df = df[df["dataset"].isin(list(datasets))]
    df = df[df["method"].isin(enhanced)]
    parts, rank_cols = [], []
    for col, higher, what in (("mcc", True, "mean test MCC with XGBoost"),
                              ("n_selected", False, "mean number of selected features")):
        table = df.groupby(["dataset", "method"])[col].mean().unstack("method")
        table = table.reindex(index=order(table.index, DATASET_ORDER), columns=enhanced)
        ranks, fr, n, dropped = _rank_block(table, higher)
        rank_cols.append(ranks)
        if fr is None:
            test = "too few datasets (or all ties) for the Friedman test"
        else:
            ptxt = "p<0.0001" if fr[1] < 1e-4 else f"p={fr[1]:.4f}"
            test = f"Friedman $\\chi^2_F={fr[0]:.2f}$, ${ptxt}$ over $N={n}$ datasets"
        if dropped:
            test += " (dropped, a mean undefined: " + ", ".join(
                dataset_label(d, tex=True) for d in dropped) + ")"
        parts.append(f"{what}: {test}")
    rows = [[method_label(m, tex=True), fmt(float(rank_cols[0][m]), 2),
             fmt(float(rank_cols[1][m]), 2)] for m in enhanced]
    caption = ("Descriptive comparison (no claim of superiority) of the "
               f"{len(enhanced)} enhanced optimizers: average rank (1 = best) of each "
               "per-dataset mean; " + "; ".join(parts) + ". It shows whether the choice of "
               "optimizer matters; with this few datasets the test has limited power.")
    return tex_table(caption, "tab:enhanced_ranks", "lcc",
                     ["Method", "Rank (MCC)", "Rank (features)"], rows)


# --- figure ---------------------------------------------------------------------------------

def feature_reduction_figure(paired: pd.DataFrame):
    """Per dataset: mean features of plain -> enhanced for every optimizer, annotated with the
    MCC difference (enhanced - plain, mean over paired runs)."""
    import matplotlib.pyplot as plt

    from phishfs.analysis.common import apply_plot_style
    apply_plot_style()
    ds_list = order(set(paired["dataset"]), DATASET_ORDER)
    ncol = min(3, max(1, len(ds_list)))
    nrow = max(1, math.ceil(len(ds_list) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(DOUBLE_COL_IN, 2.2 * nrow), squeeze=False)
    for ax in axes.flat[len(ds_list):]:
        ax.set_visible(False)
    for ax, ds in zip(axes.flat, ds_list):
        sub = paired[paired["dataset"] == ds]
        opts = list(dict.fromkeys(sub["optimizer"]))
        for i, o in enumerate(opts):
            c = sub[sub["optimizer"] == o].set_index("endpoint")
            f, m = c.loc["n_selected"], c.loc["mcc_xgb"]
            if f.missing:
                ax.text(i, 0, "missing", ha="center", va="bottom", fontsize=6, rotation=90)
                continue
            ax.plot([i, i], [f.mean_plain, f.mean_enh], color="#999999", lw=1, zorder=1)
            ax.scatter([i], [f.mean_plain], marker="o", facecolor="white",
                       edgecolor="#000000", zorder=2, label="Plain" if i == 0 else None)
            ax.scatter([i], [f.mean_enh], marker="v", color="#0072B2", zorder=3,
                       label="Enhanced" if i == 0 else None)
            dm = m.mean_enh - m.mean_plain
            txt = "ΔMCC n/a" if m.missing or not math.isfinite(dm) else f"{dm:+.3f}"
            ax.annotate(txt, (i, max(f.mean_plain, f.mean_enh)), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=5.5)
        ax.set_xticks(range(len(opts)))
        ax.set_xticklabels([method_label(sub[sub["optimizer"] == o]["plain"].iloc[0])
                            for o in opts], rotation=45, fontsize=6)
        ax.set_title(dataset_label(ds))
        ax.set_ylabel("Mean features")
        ax.margins(y=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.02, "Labels: mean XGBoost MCC difference (enhanced - plain).",
             ha="center", fontsize=6)
    fig.tight_layout()
    return fig


# --- disclosure -----------------------------------------------------------------------------

EXPLORATORY_NOTE = """\
# Exploratory and development studies: disclosure (spec section 7)

This disclosure is required by the pre-registered design (spec §7); the paper must carry it in
substance.

1. **Exploratory study used to form the hypotheses.** The hypotheses H1 (the enhancement
   E2'+E3' selects significantly fewer features) and H2 (it is not significantly worse on
   XGBoost test MCC) were formed after an exploratory study with **one run per method** on the
   same six main datasets (`results_main1`). That study is not used in the confirmatory
   analysis; it is committed as evidence before the confirmatory run (tag
   confirmatory-start).

2. **Fresh seeds.** The confirmatory runs use run indices **101-110** (`run_offset: 100`),
   never used before, so every seed (split, evaluator, optimizer, classifier) is new; earlier
   studies used runs 1-10 (development) and run 1 (exploratory).

3. **How rho = 0.25, s = 0.10 was chosen (full disclosure).**
   - The phase-2 pre-registered selection (10 runs on three development datasets with a
     mechanical rule) was started and then stopped by the user after **158 of 900** runs. No
     selection was made from it. Its partial results are committed as `results_dev`.
   - The setting was then chosen with a simpler rule on a **one-run** development study
     (`results_dev1`: Spambase and Ionosphere only; Musk incomplete). The rule picked the
     setting with the most configurations within 0.005 MCC of the best baseline, then the
     fewest features.
   - That choice was made **after** the one-run main-dataset study (`results_main1`) had
     produced results for all four (rho, s) settings. The setting was therefore **not** chosen
     blind to the main data, and the paper must not claim that it was.
   - `results_dev` (partial, 158 runs) and `results_dev1` are committed as evidence before the
     confirmatory run (tag confirmatory-start), as they are, with a
     README stating that they are partial and why. They were not finished, because finishing
     them now would not undo the fact that the main data had already been seen.

4. **Known limitation: over-pruning on Vrbančič-2020.** In the exploratory study the
   enhancement over-pruned on Vrbančič-2020 (fewer features at a cost in MCC). This is reported
   as a known limitation whether or not it recurs in the confirmatory runs.

5. **Outcome reporting.** The confirmatory claim (`tables/confirmatory_success.json`) is
   reported as pre-registered, whatever the outcome; if it fails, the paper says so and reports
   for which optimizers and datasets it held.
"""
