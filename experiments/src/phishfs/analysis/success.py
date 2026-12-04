"""The pre-registered success criterion (spec 1), evaluated as written, whatever the outcome.

Every test it uses is a row of compare.vs_reference: the same two-sided Wilcoxon signed-rank
tests, paired by run, Holm-corrected over the reference vs every other main method within one
(dataset, endpoint) family, with the direction from the signed-rank statistic -- i.e. exactly
the numbers of the main Wilcoxon table. Nothing is re-tested here.

Per configured main dataset (plus any other dataset observed in the results):

* C1 -- best baseline = the non-reference main method with the highest mean XGB MCC (ties:
  first in main_methods order). C1 holds iff that MCC comparison is NOT (Holm p < 0.05 AND the
  reference is worse). C1 is False when the best baseline cannot be established or tested: the
  reference has no records on the dataset, any main method is missing there, or the comparison
  has no valid pair (Holm p undefined).
* C2 -- the reference selects significantly fewer features (Holm p < 0.05 AND direction =
  fewer) than every main method in the config except itself and ``all``; a required method
  that is missing (or whose Holm p is undefined) makes C2 False.
* C2' -- as C2, against the configured metaheuristics only (main methods except mi, l1lr, all).

Missing methods are listed per dataset and missing datasets in ``datasets_missing``; either
makes ``complete`` False. c1_all = C1 on every dataset (False when there is none); C2 overall
iff C2 on >= 4 datasets (likewise C2'); overall = c1_all AND C2 overall. C2' is reported but
never substitutes for C2.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from phishfs.analysis.common import (DATASET_ORDER, dataset_label, escape_tex, fmt,
                                     metaheuristics, method_label, order, tex_table)
from phishfs.analysis.compare import primary_rows, vs_reference

P_THRESHOLD = 0.05
C2_MIN_DATASETS = 4
EXCLUDED_FROM_C2 = "all"

PREREGISTRATION = (
    "Pre-registered success criterion (spec section 1, fixed before any run; reported whatever "
    "the outcome). For each main dataset and endpoint (test MCC with XGBoost; number of selected "
    "features), {ref} is compared with each of the other main methods by a two-sided Wilcoxon "
    "signed-rank test paired by run, and all those comparisons are Holm-corrected together. "
    "C1 (must hold on all main datasets): against the baseline with the highest mean XGBoost "
    "MCC, {ref} shows no significant MCC loss (Holm-adjusted p >= 0.05, or the difference "
    "favours {ref}). C2 (must hold on at least 4 of the 6 main datasets): {ref} selects "
    "significantly fewer features (Holm-adjusted p < 0.05) than every main method except All. "
    "C2' (secondary): as C2, against the metaheuristic baselines only. "
    "Overall success = C1 and C2; C2' cannot substitute for C2.")


def _direction(sign: int, better: str, worse: str) -> str:
    return better if sign > 0 else worse if sign < 0 else "tie"


def _significant(row, sign: int) -> bool:
    """Holm p < threshold with the given direction (NaN p is never significant)."""
    p = float(row.p_holm)
    return (not math.isnan(p)) and p < P_THRESHOLD and int(row.sign) == sign


def _num(x):
    x = float(x)
    return None if math.isnan(x) else x


def _missing_feature() -> dict:
    return {"n": 0, "p": None, "p_holm": None, "sign": None, "direction": "missing",
            "significantly_fewer": False}


def evaluate(main_df: pd.DataFrame, reference: str, main_methods, datasets=None,
             comp: pd.DataFrame | None = None) -> dict:
    """The criterion on the main-block rows (one alpha). ``datasets``: the configured main
    datasets (cfg["datasets"]); one without reference records counts as C1, C2 and C2' False
    (None: only the datasets observed in the results). ``comp`` may pass the
    compare.vs_reference result already computed for the same arguments (it is recomputed
    otherwise, with the same function). Returns a JSON-safe dict (see module docstring)."""
    main_methods = list(main_methods)
    if comp is None:
        comp = vs_reference(main_df, reference, main_methods)
    df = primary_rows(main_df)
    df = df[df["method"].isin(main_methods)]
    others = [m for m in main_methods if m != reference]
    c2_set = [m for m in others if m != EXCLUDED_FROM_C2]
    c2p_set = [m for m in metaheuristics(main_methods) if m != reference]
    observed = set(comp["dataset"])
    expected = set(datasets) if datasets is not None else observed
    all_ds = order(expected | observed, DATASET_ORDER)
    per = {}
    for ds in all_ds:
        c = comp[comp["dataset"] == ds]
        mcc_c = c[c["endpoint"] == "mcc"].set_index("method")
        feat_c = c[c["endpoint"] == "n_selected"].set_index("method")
        present = [m for m in others if m in mcc_c.index]
        missing = [m for m in others if m not in mcc_c.index]
        means = df[df["dataset"] == ds].groupby("method")["mcc"].mean()  # NaN-skipping
        valid = [m for m in present if not math.isnan(means.get(m, np.nan))]
        best = max(valid, key=lambda m: means[m]) if valid else None  # max keeps the first tie
        b = None if best is None else mcc_c.loc[best]
        # C1 needs the reference, every main method (else the best baseline is not established)
        # and a defined Holm p for the best-baseline comparison.
        c1 = (ds in observed and not missing and b is not None
              and not math.isnan(float(b.p_holm)) and not _significant(b, -1))
        features = {m: _missing_feature() for m in others}
        for m, r in feat_c.iterrows():
            features[m] = {"n": int(r.n), "p": _num(r.p), "p_holm": _num(r.p_holm),
                           "sign": int(r.sign),
                           "direction": _direction(int(r.sign), "fewer", "more"),
                           "significantly_fewer": _significant(r, +1)}
        per[ds] = {
            "reference_present": ds in observed,
            "c1": bool(c1),
            "c2": ds in observed and all(features[m]["significantly_fewer"] for m in c2_set),
            "c2p": ds in observed and all(features[m]["significantly_fewer"] for m in c2p_set),
            "reference_mcc": _num(means.get(reference, np.nan)),
            "best_baseline": best,
            "best_baseline_mcc": None if best is None else _num(means[best]),
            "c1_n": None if b is None else int(b.n),
            "c1_p": None if b is None else _num(b.p),
            "c1_p_holm": None if b is None else _num(b.p_holm),
            "c1_sign": None if b is None else int(b.sign),
            "c1_direction": None if b is None else _direction(int(b.sign), "better", "worse"),
            "c2_baselines": c2_set, "c2p_baselines": c2p_set,
            "missing_methods": missing,
            "features": features,
        }
    c1_count = sum(per[ds]["c1"] for ds in all_ds)
    c1_all = bool(all_ds) and c1_count == len(all_ds)
    c2_count = sum(per[ds]["c2"] for ds in all_ds)
    c2p_count = sum(per[ds]["c2p"] for ds in all_ds)
    missing_ds = [ds for ds in all_ds if ds not in observed]
    return {
        "reference": reference, "main_methods": main_methods, "datasets": all_ds,
        "datasets_missing": missing_ds,
        "p_threshold": P_THRESHOLD, "c2_min_datasets": C2_MIN_DATASETS,
        "complete": bool(all_ds) and not missing_ds
        and not any(per[ds]["missing_methods"] for ds in all_ds),
        "per_dataset": per, "c1_count": int(c1_count), "c1_all": c1_all,
        "c2_count": int(c2_count), "c2": bool(c2_count >= C2_MIN_DATASETS),
        "c2p_count": int(c2p_count), "c2p": bool(c2p_count >= C2_MIN_DATASETS),
        "overall": bool(c1_all and c2_count >= C2_MIN_DATASETS),
        "preregistration": PREREGISTRATION.format(ref=method_label(reference,
                                                                   reference=reference)),
    }


def _rule_tex(ref_tex: str) -> str:
    plain = PREREGISTRATION.format(ref="\0")  # placeholder survives escaping
    txt = escape_tex(plain).replace(">=", "$\\geq$").replace("<", "$<$")
    return txt.replace("\0", ref_tex)


def _yes(b: bool) -> str:
    return "yes" if b else "no"


def _p(p) -> str:
    if p is None:
        return "--"
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def success_table(res: dict) -> str:
    """One row per dataset (C1 evidence, C2 / C2' outcome with counts) plus an Overall row;
    the caption states the pre-registered rule verbatim."""
    ref = res["reference"]
    ref_tex = method_label(ref, tex=True, reference=ref)
    rows = []
    for ds in res["datasets"]:
        d = res["per_dataset"][ds]
        n2 = sum(d["features"][m]["significantly_fewer"] for m in d["c2_baselines"])
        n2p = sum(d["features"][m]["significantly_fewer"] for m in d["c2p_baselines"])
        best = "--" if d["best_baseline"] is None else (
            f"{method_label(d['best_baseline'], tex=True, reference=ref)} "
            f"({fmt(d['best_baseline_mcc'], 4)})")
        rows.append([dataset_label(ds, tex=True), best, fmt(d["reference_mcc"], 4),
                     _p(d["c1_p_holm"]), d["c1_direction"] or "--", _yes(d["c1"]),
                     f"{n2}/{len(d['c2_baselines'])}", _yes(d["c2"]),
                     f"{n2p}/{len(d['c2p_baselines'])}", _yes(d["c2p"])])
    n = len(res["datasets"])
    rows.append(["Overall", "", "", "", "", f"{_yes(res['c1_all'])} ({res['c1_count']}/{n})", "",
                 f"{_yes(res['c2'])} ({res['c2_count']}/{n})", "",
                 f"{_yes(res['c2p'])} ({res['c2p_count']}/{n})"])
    caption = (_rule_tex(ref_tex) + " Columns: best baseline (its mean MCC), mean MCC of "
               f"{ref_tex}, Holm-adjusted $p$ and direction of that MCC comparison; for C2 and "
               "C2', the number of baselines that select significantly more features than "
               f"{ref_tex}. Overall success: {_yes(res['overall'])}.")
    header = ["Dataset", "Best baseline (MCC)", "MCC", "$p_{\\mathrm{Holm}}$", "Direction",
              "C1", "Fewer feat.", "C2", "Fewer (meta.)", "C2'"]
    return tex_table(caption, "tab:success_criterion", "llcccccccc", header, rows, wide=True,
                     midrules_before={len(rows) - 1})
