"""Which features are selected: extraction-cost tiers, selection frequency, agreement, SHAP.

Added after the main analysis (exploratory). Uses the cost tiers of configs/feature_cost.csv
(see scripts/feature_cost_labels.py) and the run records of results_confirm.

Outputs (results_confirm/features/):
  cost_tiers.csv / cost_tiers.tex   mean selected features per tier, plain vs enhanced
  cost_tiers_by_optimizer.csv       the same per optimizer (supplementary)
  agreement.tex                     features every method selects in >= 50 % of its runs
  selection_frequency.pdf/.png      selection frequency heatmaps (Hannousse-2021, Tan-2018)
  shap_enhanced_so.pdf/.png         mean |SHAP| of XGBoost on enhanced SO's consensus subset
  shap_enhanced_so.csv
Figures are copied to ../paper/figures/.

Run from experiments/:  uv run --locked python scripts/feature_analysis.py [--no-shap]
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from phishfs.analysis.common import DATASET_ORDER, dataset_label, escape_tex  # noqa: E402
from phishfs.analysis.load import load_feature_names, load_masks  # noqa: E402

RES = Path("results_confirm")
OUT = RES / "features"
PAPER = Path("../paper/figures")
ALPHA = 0.99
THRESH = 0.5
OPTIMIZERS = [
    ("GA", "ga", "ga_e@r0.25_s0.10"),
    ("PSO", "bpso", "bpso_e23@r0.25_s0.10"),
    ("GWO", "bgwo", "bgwo_e23@r0.25_s0.10"),
    ("DBO", "dbo_plain", "dbo_e23@r0.25_s0.10"),
    ("SO", "so_plain", "so_e23@r0.25_s0.10"),
    ("WO", "wo_plain", "wo_e23@r0.25_s0.10"),
]
ALL_METHODS = [m for _, p, e in OPTIMIZERS for m in (p, e)] + ["mi", "l1lr"]
TIERS = ["url", "page", "external"]
TIER_LABEL = {"url": "URL only", "page": "Page request", "external": "Third-party lookup"}
TIER_COLOUR = {"url": "#56B4E9", "page": "#E69F00", "external": "#D55E00"}
TIER_MARK = {"url": "", "page": r"$^{\ddagger}$", "external": r"$^{\dagger}$"}
SHAP_DATASETS = ["hannousse2021", "tan2018"]
SHAP_METHOD = "so_e23@r0.25_s0.10"
HEAT_DATASETS = ["hannousse2021", "tan2018"]
HEAT_TOP = 25

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "pdf.fonttype": 42,
})


def load_tiers() -> dict:
    with open("configs/feature_cost.csv") as fh:
        return {(r["dataset"], r["feature"]): r["tier"] for r in csv.DictReader(fh)}


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    if PAPER.exists():
        shutil.copy(OUT / f"{name}.pdf", PAPER / f"{name}.pdf")
    print(f"wrote {OUT / name}.pdf")


def pct(p: float, e: float) -> str:
    v = 100 * (e - p) / p
    return f"${v:+.0f}$".replace("-", "-")


# ---------------------------------------------------------------- cost tiers
def cost_tiers(masks, names, tiers, datasets):
    rows = []
    for ds in datasets:
        t = np.array([tiers[(ds, f)] for f in names[ds]])
        for lab, plain, enh in OPTIMIZERS:
            for variant, mid in (("plain", plain), ("enhanced", enh)):
                m = masks[(ds, mid, ALPHA)]
                row = {"dataset": ds, "optimizer": lab, "variant": variant}
                for k in TIERS:
                    row[f"D_{k}"] = int((t == k).sum())
                    row[f"n_{k}"] = float(m[:, t == k].sum(axis=1).mean())
                    row[f"any_{k}"] = float(m[:, t == k].any(axis=1).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def cost_table(df: pd.DataFrame) -> str:
    """Mean over the six optimizers of the mean number of selected features per tier."""
    g = df.groupby(["dataset", "variant"]).mean(numeric_only=True)
    lines = []
    tot = {k: [0.0, 0.0] for k in TIERS}
    for ds in [d for d in DATASET_ORDER if d in set(df["dataset"])]:
        cells = [dataset_label(ds, tex=True)]
        for k in TIERS:
            d = int(g.loc[(ds, "plain"), f"D_{k}"])
            p, e = g.loc[(ds, "plain"), f"n_{k}"], g.loc[(ds, "enhanced"), f"n_{k}"]
            if d == 0:
                cells += ["0", "--", "--", "--"]
                continue
            tot[k][0] += p
            tot[k][1] += e
            cells += [str(d), f"{p:.1f}", f"{e:.1f}", pct(p, e)]
        lines.append(" & ".join(cells) + r" \\")
    head = (r"\begin{tabular}{l rrrr rrrr rrrr}" "\n" r"\toprule" "\n"
            r" & \multicolumn{4}{c}{URL only} & \multicolumn{4}{c}{Page request} & "
            r"\multicolumn{4}{c}{Third-party lookup} \\" "\n"
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}" "\n"
            r"Dataset & $D$ & Plain & Enh. & \% & $D$ & Plain & Enh. & \% & $D$ & Plain & Enh."
            r" & \% \\" "\n" r"\midrule")
    total = ["Sum over datasets"]
    for k in TIERS:
        p, e = tot[k]
        total += ["", f"{p:.1f}", f"{e:.1f}", pct(p, e)]
    total = " & ".join(total)
    return "\n".join([head, *lines, r"\midrule", total + r" \\", r"\bottomrule", r"\end{tabular}"])


# ------------------------------------------------------------- agreement
def agreement_table(masks, names, tiers, datasets) -> str:
    lines = []
    for ds in datasets:
        freq = np.vstack([masks[(ds, m, ALPHA)].mean(axis=0) for m in ALL_METHODS])
        idx = np.flatnonzero((freq >= THRESH).all(axis=0))
        feats = [escape_tex(names[ds][i]) + TIER_MARK[tiers[(ds, names[ds][i])]] for i in idx]
        lines.append(f"{dataset_label(ds, tex=True)} & {len(idx)} & {', '.join(feats)} \\\\")
    return "\n".join(lines)


# ----------------------------------------------------------------- heatmap
def heatmap(masks, names, tiers) -> None:
    cmap = LinearSegmentedColormap.from_list("w2b", ["#FFFFFF", "#08306B"])
    n = len(HEAT_DATASETS)
    fig, axes = plt.subplots(1, n, figsize=(7.0, 0.142 * HEAT_TOP + 1.0))
    cols = [(lab, v, mid) for lab, p, e in OPTIMIZERS for v, mid in (("P", p), ("E", e))]
    for ax, ds in zip(axes, HEAT_DATASETS):
        freq = np.vstack([masks[(ds, mid, ALPHA)].mean(axis=0) for _, _, mid in cols]).T
        order = np.argsort(-freq.mean(axis=1), kind="stable")[:HEAT_TOP]
        F = freq[order]
        im = ax.imshow(F, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(cols)), [v for _, v, _ in cols], fontsize=6.5)
        ax.set_yticks(range(len(order)), [names[ds][i] for i in order], fontsize=6.5)
        ax.tick_params(length=0)
        for x in np.arange(1.5, len(cols) - 1, 2):
            ax.axvline(x, color="white", lw=1.6)
        for j, (lab, _, _) in enumerate(cols[::2]):
            ax.text(2 * j + 0.5, -1.0, lab, ha="center", va="bottom", fontsize=7,
                    fontweight="bold")
        for y, i in enumerate(order):
            ax.add_patch(plt.Rectangle((-1.15, y - 0.4), 0.45, 0.8, clip_on=False,
                                       color=TIER_COLOUR[tiers[(ds, names[ds][i])]], lw=0))
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_title(dataset_label(ds), pad=16)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.yaxis.set_tick_params(pad=9)
    cax = fig.add_axes([0.35, 0.035, 0.3, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Selection frequency over 10 runs (P = plain, E = enhanced)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.4)
    fig.legend(handles=[Patch(color=TIER_COLOUR[k], label=TIER_LABEL[k]) for k in TIERS],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.0, handleheight=0.8)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.88, bottom=0.12, wspace=0.75)
    save(fig, "selection_frequency")


# -------------------------------------------------------------------- SHAP
def shap_figure(masks, names, tiers) -> None:
    from phishfs.analysis.shap_analysis import SHAP_RUN, explain, shap_subset
    from phishfs.config import load_config
    from phishfs.run import prepare_split

    cfg = load_config("configs/confirm.yaml")
    rows = []
    for ds in SHAP_DATASETS:
        idx, freq = shap_subset(masks[(ds, SHAP_METHOD, ALPHA)], THRESH)
        sp = prepare_split(ds, SHAP_RUN, cfg)
        assert sp.feature_names == list(names[ds]), ds
        sv, X_s = explain(sp.X_tr[:, idx], sp.y_tr, sp.X_te[:, idx], sp.seed_split)
        imp = np.abs(sv).mean(axis=0)
        # Direction: correlation of the feature value with its SHAP value (+ = pushes to phishing).
        corr = [np.corrcoef(X_s[:, j], sv[:, j])[0, 1] if X_s[:, j].std() > 0 else np.nan
                for j in range(len(idx))]
        for j, i in enumerate(idx):
            rows.append({"dataset": ds, "feature": names[ds][i], "tier": tiers[(ds, names[ds][i])],
                         "mean_abs_shap": imp[j], "value_shap_corr": corr[j],
                         "selection_freq": freq[i], "subset_size": len(idx)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shap_enhanced_so.csv", index=False)

    k = 12
    fig, axes = plt.subplots(1, len(SHAP_DATASETS), figsize=(7.0, 2.7))
    for ax, ds in zip(axes, SHAP_DATASETS):
        d = df[df.dataset == ds].sort_values("mean_abs_shap", ascending=False).head(k)[::-1]
        y = np.arange(len(d))
        ax.barh(y, d.mean_abs_shap, color=[TIER_COLOUR[t] for t in d.tier], height=0.68,
                edgecolor="none")
        ax.set_yticks(y, d.feature, fontsize=7)
        for yi, (v, c) in enumerate(zip(d.mean_abs_shap, d.value_shap_corr)):
            sign = "" if np.isnan(c) else ("+" if c > 0 else "−")
            ax.text(v + 0.02 * d.mean_abs_shap.max(), yi, sign, va="center", fontsize=7)
        n_sub = int(d.subset_size.iloc[0])
        ax.set_title(f"{dataset_label(ds)} ({n_sub} features)")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E0E0E0", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xlim(0, d.mean_abs_shap.max() * 1.12)
    fig.legend(handles=[Patch(color=TIER_COLOUR[t], label=TIER_LABEL[t]) for t in TIERS],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04),
               handlelength=1.0, handleheight=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.0)
    save(fig, "shap_enhanced_so")


def main(do_shap: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    masks = load_masks(RES, "main")
    names = load_feature_names(RES, "main")
    tiers = load_tiers()
    datasets = [d for d in DATASET_ORDER if d in names]

    df = cost_tiers(masks, names, tiers, datasets)
    df.to_csv(OUT / "cost_tiers_by_optimizer.csv", index=False)
    df.groupby(["dataset", "variant"]).mean(numeric_only=True).to_csv(OUT / "cost_tiers.csv")
    (OUT / "cost_tiers.tex").write_text(cost_table(df) + "\n")
    (OUT / "agreement.tex").write_text(agreement_table(masks, names, tiers, datasets) + "\n")
    print(f"wrote {OUT}/cost_tiers.tex, agreement.tex")
    heatmap(masks, names, tiers)
    if do_shap:
        shap_figure(masks, names, tiers)


if __name__ == "__main__":
    main("--no-shap" not in sys.argv)
