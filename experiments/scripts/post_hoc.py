"""Post-hoc (exploratory) analyses on results_confirm, added after the main analysis.

1. Equivalence of XGB test MCC, enhanced vs plain, per (optimizer, dataset): paired
   Wilcoxon TOST with margin +/-MARGIN, Holm across the 6 optimizers within each dataset;
   plus the paired mean difference with a 90 % t-interval (the TOST-consistent CI).
2. Plain subset size vs feature reduction: one point per (optimizer, dataset), Spearman.

Run from experiments/:  uv run --locked python scripts/post_hoc.py
Writes results_confirm/post_hoc/{equivalence.csv,.tex, reduction_vs_size.csv,.pdf, summary.txt}.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from phishfs.analysis.common import DATASET_ORDER, dataset_label
from phishfs.analysis.compare import primary_rows
from phishfs.analysis.confirm import optimizer_name
from phishfs.analysis.load import load_runs
from phishfs.analysis.stats import holm

warnings.filterwarnings("ignore")
MARGIN = 0.01
ALPHA = 0.05
RES = Path("results_confirm")
OUT = RES / "post_hoc"
LABEL = {"ga": "GA", "bpso": "PSO", "bgwo": "GWO", "dbo": "DBO", "so": "SO", "wo": "WO"}


def tost(d: np.ndarray, m: float) -> float:
    """Paired Wilcoxon TOST: H0 |mean shift| >= m. Returns max of the two one-sided p."""
    p_lo = stats.wilcoxon(d + m, alternative="greater").pvalue
    p_hi = stats.wilcoxon(d - m, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cfg = yaml.safe_load(open("configs/confirm.yaml"))
    pairs = cfg["enhancement_pairs"]
    df = primary_rows(load_runs(RES, "main"))
    dims = df[df["method"] == "all"].groupby("dataset")["n_selected"].first()
    datasets = [d for d in DATASET_ORDER if d in set(df["dataset"])]

    rows = []
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        block = []
        for plain, enh in pairs:
            pr = sub[sub["method"] == plain][["run", "mcc", "n_selected"]]
            er = sub[sub["method"] == enh][["run", "mcc", "n_selected"]]
            pair = er.merge(pr, on="run", suffixes=("_e", "_p")).dropna()
            d = (pair["mcc_e"] - pair["mcc_p"]).to_numpy(float)
            n = len(d)
            mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
            half = stats.t.ppf(1 - ALPHA, n - 1) * se  # 90 % two-sided CI
            fp, fe = pair["n_selected_p"].mean(), pair["n_selected_e"].mean()
            block.append({
                "dataset": ds, "optimizer": optimizer_name(plain), "n": n,
                "d_mcc": mean, "ci90_lo": mean - half, "ci90_hi": mean + half,
                "p_tost": tost(d, MARGIN),
                "feat_plain": fp, "feat_enh": fe, "D": int(dims[ds]),
                "frac_plain": fp / dims[ds], "reduction_pct": 100 * (1 - fe / fp)})
        for b, pa in zip(block, holm([b["p_tost"] for b in block])):
            b["p_tost_holm"] = float(pa)
            b["equivalent"] = bool(pa < ALPHA)
        rows += block
    eq = pd.DataFrame(rows)
    eq.to_csv(OUT / "equivalence.csv", index=False)

    # LaTeX table: optimizer rows x dataset columns, "dMCC [CI] p" with equivalence mark
    opts = [optimizer_name(p) for p, _ in pairs]
    lines = [r"\begin{tabular}{l" + "c" * len(datasets) + "}", r"\toprule",
             "Optimizer & " + " & ".join(dataset_label(d) for d in datasets) + r" \\",
             r"\midrule"]
    for o in opts:
        cells = []
        for ds in datasets:
            r = eq[(eq.optimizer == o) & (eq.dataset == ds)].iloc[0]
            mark = r"$^{\checkmark}$" if r.equivalent else ""
            cells.append(f"{r.d_mcc:+.4f}{mark} [{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}]")
        lines.append(LABEL[o] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "equivalence.tex").write_text("\n".join(lines) + "\n")

    # Reduction vs plain subset size
    red = eq[["dataset", "optimizer", "D", "feat_plain", "feat_enh", "frac_plain",
              "reduction_pct"]]
    red.to_csv(OUT / "reduction_vs_size.csv", index=False)
    rho_abs = stats.spearmanr(red.feat_plain, red.reduction_pct)
    rho_frac = stats.spearmanr(red.frac_plain, red.reduction_pct)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    markers = dict(zip(datasets, "osD^vP"))
    colors = dict(zip(opts, plt.get_cmap("tab10").colors))
    for _, r in red.iterrows():
        ax.scatter(r.frac_plain, r.reduction_pct, marker=markers[r.dataset],
                   color=colors[r.optimizer], s=36, edgecolor="k", linewidth=0.4)
    ax.axhline(0, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("Plain optimizer subset size (fraction of features)")
    ax.set_ylabel("Feature reduction by E2+E3 (%)")
    ax.set_title(f"Spearman ρ = {rho_frac.statistic:.2f} (p = {rho_frac.pvalue:.1g})",
                 fontsize=9)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], marker="o", ls="", color=colors[o], label=LABEL[o]) for o in opts]
    h2 = [Line2D([], [], marker=markers[d], ls="", color="grey", label=dataset_label(d))
          for d in datasets]
    ax.legend(handles=h1 + h2, fontsize=6.5, ncol=2, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "reduction_vs_size.pdf")

    n_eq = int(eq.equivalent.sum())
    inside = int(((eq.ci90_lo > -MARGIN) & (eq.ci90_hi < MARGIN)).sum())
    summary = [
        "POST-HOC / EXPLORATORY analyses (not part of the planned analysis).",
        f"Equivalence (Wilcoxon TOST, margin +/-{MARGIN} MCC, Holm per dataset): "
        f"{n_eq}/{len(eq)} cells equivalent.",
        f"90% t-CI of the paired MCC difference inside +/-{MARGIN}: {inside}/{len(eq)} cells.",
        "Per optimizer (equivalent cells): " + ", ".join(
            f"{LABEL[o]} {int(eq[eq.optimizer == o].equivalent.sum())}/6" for o in opts),
        "Not equivalent: " + "; ".join(
            f"{LABEL[r.optimizer]}@{r.dataset} d={r.d_mcc:+.4f} "
            f"CI[{r.ci90_lo:+.4f},{r.ci90_hi:+.4f}] p_holm={r.p_tost_holm:.3f}"
            for r in eq[~eq.equivalent].itertuples()),
        f"Spearman(plain features, reduction %) = {rho_abs.statistic:.2f} "
        f"(p={rho_abs.pvalue:.2g}); Spearman(plain fraction of D, reduction %) = "
        f"{rho_frac.statistic:.2f} (p={rho_frac.pvalue:.2g}); n={len(red)}.",
    ]
    (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
