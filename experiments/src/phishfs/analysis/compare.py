"""Pre-specified comparisons (spec 8.1): reference method vs each main method, Friedman ranks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from phishfs.analysis.common import DATASET_ORDER, DEFAULT_MAIN_METHODS, PRIMARY_CLF, order
from phishfs.analysis.stats import a12, average_ranks, friedman, holm, nemenyi_cd, wilcoxon_paired

# endpoint -> True if higher is better
ENDPOINTS = {"mcc": True, "n_selected": False}


def primary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The XGB rows (one per run), which carry the primary and co-primary endpoints."""
    return df[df["classifier"] == PRIMARY_CLF] if "classifier" in df else df


COMPARISON_COLUMNS = ["dataset", "endpoint", "method", "n", "p", "p_holm", "a12", "sign"]


def vs_reference(df: pd.DataFrame, reference: str | None, main_methods) -> pd.DataFrame:
    """The reference method vs every other main method, per dataset x endpoint, paired by run.

    Columns: dataset, endpoint, method, n (pairs used), p (two-sided Wilcoxon),
    p_holm (Holm over the methods within one dataset x endpoint), a12 (probability that
    the reference is better: larger MCC, or fewer features), sign (+1 if the reference is
    better by the signed-rank statistic, i.e. W+ > W- over the non-zero paired differences,
    -1 if worse, 0 if W+ = W- or every difference is zero; see signed_rank_sign).
    A12 is the unpaired Vargha-Delaney measure computed on the paired subset.
    NaN pairs are dropped. With reference None the result is empty.
    """
    df = primary_rows(df)
    rows = []
    for ds in order(df["dataset"].unique(), DATASET_ORDER):
        sub = df[df["dataset"] == ds]
        if reference is None or reference not in set(sub["method"]):
            continue
        ref = sub[sub["method"] == reference]
        others = [m for m in order(sub["method"].unique(), main_methods)
                  if m != reference and m in main_methods]
        for endpoint, higher in ENDPOINTS.items():
            block = [{"dataset": ds, "endpoint": endpoint, "method": m,
                      **paired_test(ref, sub[sub["method"] == m], endpoint, higher)}
                     for m in others]
            adj = holm([b["p"] for b in block])
            for b, pa in zip(block, adj):
                b["p_holm"] = float(pa)
            rows += block
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def paired_test(ref: pd.DataFrame, oth: pd.DataFrame, endpoint: str, higher: bool) -> dict:
    """n, p, a12, sign of the reference rows vs another method's rows of one dataset, paired by
    run (NaN pairs dropped); values are oriented so that "larger is better" for the reference
    (``higher`` False negates both, e.g. n_selected). The one test behind every comparison."""
    pair = ref[["run", endpoint]].merge(oth[["run", endpoint]], on="run",
                                        suffixes=("", "_o")).dropna()
    x = pair[endpoint].to_numpy(float)
    y = pair[f"{endpoint}_o"].to_numpy(float)
    if not higher:
        x, y = -x, -y
    d = x - y
    if not len(d):
        return {"n": 0, "p": float("nan"), "a12": float("nan"), "sign": 0}
    return {"n": len(d), "p": wilcoxon_paired(x, y), "a12": a12(x, y),
            "sign": int(signed_rank_sign(d))}


def vs_other(ref_df: pd.DataFrame, other_df: pd.DataFrame, reference: str,
             other: str) -> pd.DataFrame:
    """The reference (rows of ref_df) vs one other method (rows of other_df, e.g. another
    block), per dataset, on both endpoints; Holm over those 2 endpoints within a dataset.

    Same tests, orientation and sign convention as vs_reference (see paired_test). Columns:
    COMPARISON_COLUMNS plus ref_mean and other_mean (the raw endpoint means over the pairs).
    Datasets where either method is missing are skipped.
    """
    ref_df, other_df = primary_rows(ref_df), primary_rows(other_df)
    ref_df = ref_df[ref_df["method"] == reference]
    other_df = other_df[other_df["method"] == other]
    rows = []
    both = set(ref_df["dataset"]) & set(other_df["dataset"])
    for ds in order(both, DATASET_ORDER):
        ref, oth = ref_df[ref_df["dataset"] == ds], other_df[other_df["dataset"] == ds]
        block = []
        for endpoint, higher in ENDPOINTS.items():
            pair = ref[["run", endpoint]].merge(oth[["run", endpoint]], on="run",
                                                suffixes=("", "_o")).dropna()
            block.append({"dataset": ds, "endpoint": endpoint, "method": other,
                          **paired_test(ref, oth, endpoint, higher),
                          "ref_mean": float(pair[endpoint].mean()) if len(pair) else np.nan,
                          "other_mean": float(pair[f"{endpoint}_o"].mean())
                          if len(pair) else np.nan})
        for b, pa in zip(block, holm([b["p"] for b in block])):
            b["p_holm"] = float(pa)
        rows += block
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS + ["ref_mean", "other_mean"])


def signed_rank_sign(d) -> int:
    """sign(W+ - W-) of the Wilcoxon signed-rank test on differences d (zeros dropped)."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if not len(d):
        return 0
    r = rankdata(np.abs(d))
    return int(np.sign(r[d > 0].sum() - r[d < 0].sum()))


def evals_to_best(record) -> int:
    """Evaluation count at which the run's final best fitness was reached.

    ``record`` is a run record (or row) holding ``improvements`` and/or ``history``. The exact
    improvement log is used when present and non-empty; older records fall back to the first
    logged history point at the final best (quantised to the history grid). A bare history
    array is also accepted.
    """
    if not isinstance(record, dict):
        record = {"history": record}
    imp = record.get("improvements")
    if imp is not None and len(imp):
        return int(imp[-1][0])
    h = np.asarray(record["history"], dtype=float).reshape(-1, 2)
    final = h[-1, 1]
    return int(h[np.argmax(h[:, 1] <= final), 0])


def rank_summary(df: pd.DataFrame, main_methods=None) -> dict:
    """Average ranks / Friedman on per-dataset mean primary MCC over the main methods.

    Datasets where any main method's mean is NaN (or missing) are dropped and listed.
    """
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    df = primary_rows(df)
    df = df[df["method"].isin(main_methods)]
    means = df.groupby(["dataset", "method"])["mcc"].mean()  # skips NaN (nanmean)
    table = means.unstack("method")
    table = table.reindex(index=order(table.index, DATASET_ORDER),
                          columns=order(table.columns, main_methods))
    dropped = [ds for ds in table.index if table.loc[ds].isna().any()]
    table = table.drop(index=dropped)
    n, k = table.shape
    out = {"table": table, "dropped": dropped, "n": n, "k": k,
           "ranks": average_ranks(table) if n else pd.Series(dtype=float),
           "friedman": None, "cd": None}
    if n >= 2 and k >= 3:
        out["friedman"] = friedman(table)
        out["cd"] = nemenyi_cd(k, n)
    return out
