"""Build the paper's appendices (results_confirm/appendix.tex, copied to ../paper/appendix.tex) from results_confirm.

Contents: full XGBoost metrics per dataset; MCC with random forest and logistic regression;
stability (Phi, Jaccard); feature-selection time; selected features per extraction-cost tier
and optimizer; the cost tier of every feature; SHAP values of the enhanced SO subsets.
Needs scripts/feature_analysis.py to have been run (for the SHAP and tier CSVs).

Run from experiments/:  uv run --locked python scripts/appendix.py
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from phishfs.analysis.common import DATASET_ORDER, escape_tex
from phishfs.analysis.load import load_feature_names, load_masks, load_runs
from phishfs.analysis.stability import _phi, mean_pairwise_jaccard

RES = Path("results_confirm")
FEAT = RES / "features"
OUT = RES / "appendix.tex"
PAPER = Path("../paper/appendix.tex")  # copied there when the paper folder exists
ALPHA = 0.99
OPT = [("GA", "ga", "ga_e@r0.25_s0.10"), ("PSO", "bpso", "bpso_e23@r0.25_s0.10"),
       ("GWO", "bgwo", "bgwo_e23@r0.25_s0.10"), ("DBO", "dbo_plain", "dbo_e23@r0.25_s0.10"),
       ("SO", "so_plain", "so_e23@r0.25_s0.10"), ("WO", "wo_plain", "wo_e23@r0.25_s0.10")]
METHODS = [(lab, mid) for o, p, e in OPT for lab, mid in ((o, p), (o + "+E", e))]
METHODS += [("MI filter", "mi"), ("L1-LR", "l1lr"), ("All", "all")]
DS_TEX = {"phiusiil": "PhiUSIIL", "phiusiil_nosim": "PhiUSIIL-noSim", "uci_phish": "UCI-Phish",
          "tan2018": "Tan-2018", "hannousse2021": "Hannousse-2021",
          "vrbancic2020": r"Vrban\v{c}i\v{c}-2020"}
DS_SHORT = {"phiusiil": "PhiUSIIL", "phiusiil_nosim": "noSim", "uci_phish": "UCI",
            "tan2018": "Tan", "hannousse2021": "Hannousse", "vrbancic2020": r"Vrban\v{c}i\v{c}"}


def ms(x, d: int = 4) -> str:
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{d}f} $\\pm$ {x.std(ddof=1):.{d}f}"


def table(caption: str, label: str, spec: str, header: str, body: list[str],
          size: str = r"\scriptsize") -> str:
    return "\n".join([r"\begin{table}[htbp]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}",
                      rf"\caption{{{caption}}}\label{{{label}}}",
                      # shrink only the tables that are wider than the text block
                      r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
                      rf"\begin{{tabular}}{{{spec}}}",
                      r"\toprule", header + r" \\", r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}}", r"\end{table}", ""])


def method_rows(fn, datasets) -> list[str]:
    rows = []
    for i, (lab, mid) in enumerate(METHODS):
        if i in (12,):
            rows.append(r"\midrule")
        rows.append(" & ".join([lab, *(fn(ds, mid) for ds in datasets)]) + r" \\")
    return rows


def main() -> None:
    df = load_runs(RES, "main")
    df = df[np.isclose(df["alpha"], ALPHA)]
    masks = load_masks(RES, "main")
    names = load_feature_names(RES, "main")
    datasets = [d for d in DATASET_ORDER if d in names]
    xgb = df[df.classifier == "xgb"]
    parts = []

    # S1: full XGBoost metrics per dataset.
    parts.append(r"\FloatBarrier" "\n" r"\section{Detection quality with XGBoost}\label{app:xgb}" "\n"
                 "Mean $\\pm$ standard deviation over the ten paired runs of the number of "
                 "selected features $|S|$ and of the test-set metrics of XGBoost trained on the "
                 "selected features (positive class: phishing; decision threshold 0.5). "
                 "FPR: false-positive rate (legitimate sites flagged); FNR: false-negative rate "
                 "(phishing sites missed).\n")
    cols = [("n_selected", 1), ("mcc", 4), ("acc", 4), ("f1", 4), ("auc", 4), ("fpr", 4),
            ("fnr", 4)]
    for k, ds in enumerate(datasets, start=1):
        body = []
        for i, (lab, mid) in enumerate(METHODS):
            if i == 12:
                body.append(r"\midrule")
            sub = xgb[(xgb.dataset == ds) & (xgb.method == mid)].sort_values("run")
            assert len(sub) == 10, (ds, mid, len(sub))
            body.append(" & ".join([lab, *(ms(sub[c], d) for c, d in cols)]) + r" \\")
        parts.append(table(f"{DS_TEX[ds]}: XGBoost test metrics (mean $\\pm$ s.d., 10 runs). "
                           "+E: with E2 and E3 ($\\rho = 0.25$, $s = 0.10$).",
                           f"tab:s-xgb-{ds}", "l" + "c" * len(cols),
                           r"Method & $|S|$ & MCC & Accuracy & F1 & ROC AUC & FPR & FNR", body))

    # S2: secondary classifiers.
    parts.append(r"\FloatBarrier" "\n" r"\section{Secondary classifiers}\label{app:secondary}" "\n"
                 "Test MCC (mean $\\pm$ s.d., 10 runs) of random forest (300 trees) and "
                 "logistic regression (L2, $C = 1$) trained on the same selected subsets.\n")
    hdr = "Method & " + " & ".join(DS_SHORT[d] for d in datasets)
    for clf, name in (("rf", "Random forest"), ("lr", "Logistic regression")):
        d_ = df[df.classifier == clf]
        parts.append(table(f"{name}: test MCC.", f"tab:s-{clf}", "l" + "c" * len(datasets), hdr,
                           method_rows(lambda ds, mid: ms(
                               d_[(d_.dataset == ds) & (d_.method == mid)]["mcc"]), datasets)))

    # S3: stability.
    parts.append(r"\FloatBarrier" "\n" r"\section{Stability of the selected subsets}\label{app:stability}" "\n"
                 "Stability $\\Phi$ of Nogueira et al.\\ over the ten subsets a method selects "
                 "on a dataset (1: identical subsets; about 0: no more similar than random "
                 "subsets of the same sizes), and mean pairwise Jaccard similarity of the "
                 "subsets. For All, every run selects every feature.\n")

    def phi(ds, mid):
        v = _phi(masks[(ds, mid, ALPHA)].astype(float))
        return "1.000" if v is None else f"{v:.3f}"

    def jac(ds, mid):
        return f"{mean_pairwise_jaccard(masks[(ds, mid, ALPHA)]):.3f}"

    parts.append(table("Stability $\\Phi$ over 10 runs.", "tab:s-phi", "l" + "c" * len(datasets),
                       hdr, method_rows(phi, datasets), r"\footnotesize"))
    parts.append(table("Mean pairwise Jaccard similarity of the 10 selected subsets.",
                       "tab:s-jaccard", "l" + "c" * len(datasets), hdr,
                       method_rows(jac, datasets), r"\footnotesize"))

    # S4: feature-selection time.
    parts.append(r"\FloatBarrier" "\n" r"\section{Feature-selection time}\label{app:time}" "\n"
                 "Wall-clock time of feature selection in seconds (mean $\\pm$ s.d., 10 runs), "
                 "single-threaded worker processes on an Apple M1 Max.\n")
    parts.append(table("Feature-selection time (s).", "tab:s-time", "l" + "c" * len(datasets),
                       hdr, method_rows(lambda ds, mid: ms(
                           xgb[(xgb.dataset == ds) & (xgb.method == mid)]["fs_time_s"], 1),
                           datasets)))

    # S5: cost tiers per optimizer.
    tiers_df = pd.read_csv(FEAT / "cost_tiers_by_optimizer.csv")
    parts.append(r"\FloatBarrier" "\n" r"\section{Selected features by extraction cost}\label{app:tiers}" "\n"
                 "Mean number of selected features per extraction-cost tier (URL only; page "
                 "request; third-party lookup), plain vs enhanced, for each optimizer. "
                 "Tiers are defined in Appendix~\\ref{app:labels}.\n")
    body = []
    for ds in datasets:
        sub = tiers_df[tiers_df.dataset == ds]
        has_ext = sub["D_external"].iloc[0] > 0
        for j, (o, _, _) in enumerate(OPT):
            r = sub[sub.optimizer == o].set_index("variant")
            cells = [DS_TEX[ds] if j == 0 else "", o]
            for t in ("url", "page", "external"):
                if t == "external" and not has_ext:
                    cells += ["--", "--"]
                else:
                    cells += [f"{r.loc['plain', f'n_{t}']:.1f}", f"{r.loc['enhanced', f'n_{t}']:.1f}"]
            body.append(" & ".join(cells) + r" \\")
        body.append(r"\addlinespace")
    body = body[:-1]
    parts.append(table("Mean number of selected features per cost tier (P: plain, E: enhanced).",
                       "tab:s-tiers", "llcccccc",
                       r" & & \multicolumn{2}{c}{URL only} & \multicolumn{2}{c}{Page request} & "
                       r"\multicolumn{2}{c}{Third-party} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}"
                       r"\cmidrule(lr){7-8}" "\n" r"Dataset & Optimizer & P & E & P & E & P & E",
                       body))

    # S6: tier of every feature.
    with open("configs/feature_cost.csv") as fh:
        labels = list(csv.DictReader(fh))
    parts.append(r"\FloatBarrier" "\n" r"\section{Extraction-cost tier of every feature}"
                 r"\label{app:labels}" "\n"
                 "\\emph{URL only}: computed from the URL string, possibly with static lists "
                 "(top-level domains, brand names, shortener domains); no network access. "
                 "\\emph{Page request}: needs a request to the website (HTML or JavaScript "
                 "content, redirects, TLS certificate, response time). \\emph{Third-party "
                 "lookup}: needs a WHOIS, DNS or ASN lookup, a search-engine index, a traffic or "
                 "page-rank service, or a phishing blacklist. Labels follow the feature groups "
                 "given by each dataset's authors. Features not listed below are URL-only. "
                 "PhiUSIIL-noSim has the features of PhiUSIIL except URLSimilarityIndex.\n")
    parts.append(r"\begingroup\raggedright")
    for ds in [d for d in datasets if d != "phiusiil_nosim"]:
        parts.append(rf"\paragraph{{{DS_TEX[ds]}}}")
        for t, name in (("page", "Page request"), ("external", "Third-party lookup")):
            feats = [escape_tex(r["feature"]) for r in labels
                     if r["dataset"] == ds and r["tier"] == t]
            if feats:
                parts.append(rf"\emph{{{name}}} ({len(feats)}): " + ", ".join(feats) + ".")
        parts.append("")
    parts.append(r"\par\endgroup")

    # S7: SHAP.
    shap = pd.read_csv(FEAT / "shap_enhanced_so.csv")
    parts.append(r"\FloatBarrier" "\n" r"\section{SHAP values of the enhanced SO subsets}\label{app:shap}" "\n"
                 "Mean absolute TreeSHAP value (log-odds) of XGBoost trained on run 1's training "
                 "split with the features that enhanced SO selected in at least half of its "
                 "runs, explained on 2,000 test rows. Direction: sign of the correlation between "
                 "a feature's value and its SHAP value (+: higher values push towards "
                 "phishing). Freq.: selection frequency of the feature by enhanced SO.\n")
    tier_name = {"url": "URL", "page": "Page", "external": "Third-party"}
    for ds in shap.dataset.unique():
        d = shap[shap.dataset == ds].sort_values("mean_abs_shap", ascending=False)
        body = [f"{i + 1} & {escape_tex(r.feature)} & {tier_name[r.tier]} & "
                f"{r.mean_abs_shap:.3f} & "
                f"{'' if np.isnan(r.value_shap_corr) else ('+' if r.value_shap_corr > 0 else '$-$')}"
                f" & {r.selection_freq:.1f} \\\\" for i, r in enumerate(d.itertuples())]
        parts.append(table(f"{DS_TEX[ds]}: SHAP importance of the enhanced SO subset.",
                           f"tab:s-shap-{ds}", "rllccc",
                           r"Rank & Feature & Tier & Mean $|$SHAP$|$ & Direction & Freq.", body,
                           r"\footnotesize"))

    parts[0] = parts[0].replace("{app:xgb}\n", "{app:xgb}\n" + "In these appendices, GA, PSO, GWO, DBO, SO and WO denote the plain optimizers "
                 "and +E the same optimizer with E2 ($\\rho = 0.25$) and E3 ($s = 0.10$). All "
                 "values are means (with standard deviations where shown) over the ten paired runs. ", 1)
    doc = "\n".join([
        "% Generated by experiments/scripts/appendix.py -- do not edit by hand.",
        "% The values are computed from the per-run records released with the code.",
        "", *parts, ""])
    OUT.write_text(doc)
    if PAPER.parent.exists():
        shutil.copy(OUT, PAPER)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
