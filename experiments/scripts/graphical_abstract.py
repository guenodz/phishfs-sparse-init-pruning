"""Graphical abstract for the SWEVO submission.

Left: how E2 and E3 attach to any binary optimizer under one evaluation budget.
Right: mean feature reduction per optimizer (bar), its range over the six datasets (line) and the
number of datasets with significantly fewer features and no significant MCC loss.
Numbers come from results_confirm/tables/paired_enhancement.json.

Run from experiments/:  uv run --locked python scripts/graphical_abstract.py
Writes results_confirm/figures/graphical_abstract.{pdf,png} (copied to ../paper/figures/ if present).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

RES = Path("results_confirm")
OUT = RES / "figures" / "graphical_abstract.pdf"
PAPER = Path("../paper/figures")
ALPHA_SIG = 0.05

# Same colours as the paper's other figures (Okabe-Ito).
OPT = [("GA", "ga", "#E69F00"), ("PSO", "bpso", "#56B4E9"), ("GWO", "bgwo", "#009E73"),
       ("DBO", "dbo", "#D55E00"), ("SO", "so", "#0072B2"), ("WO", "wo", "#CC79A7")]
INK, INK2, RULE = "#191919", "#666666", "#D9D9D9"
E_COL, BOX = "#0072B2", "#F2F2F2"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
})


def summary() -> list[dict]:
    rows = json.loads((RES / "tables" / "paired_enhancement.json").read_text())
    out = []
    for label, key, colour in OPT:
        size = [r for r in rows if r["optimizer"] == key and r["endpoint"] == "n_selected"]
        mcc = {r["dataset"]: r for r in rows if r["optimizer"] == key and r["endpoint"] == "mcc_xgb"}
        red = [100 * (1 - r["mean_enh"] / r["mean_plain"]) for r in size]
        both = sum(1 for r in size
                   if r["p_holm"] < ALPHA_SIG and r["mean_enh"] < r["mean_plain"]
                   and not (mcc[r["dataset"]]["p_holm"] < ALPHA_SIG
                            and mcc[r["dataset"]]["mean_enh"] < mcc[r["dataset"]]["mean_plain"]))
        out.append(dict(label=label, colour=colour, mean=sum(red) / len(red),
                        lo=min(red), hi=max(red), both=both, n=len(size)))
    return out


def box(ax, x, y, w, h, title, body, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018",
                                fc=BOX, ec=edge, lw=1.0))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=8.2, fontweight="bold")
    ax.text(x + w / 2, y + h / 2 - 0.045, body, ha="center", va="center", fontsize=7, color=INK,
            linespacing=1.25)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9,
                                 lw=1.0, color=INK2))


def left_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.98, "Two add-ons for any binary metaheuristic", fontsize=9.5,
            fontweight="bold", va="top")
    w, h, y = 0.29, 0.44, 0.34
    xs = [0.0, 0.355, 0.71]
    box(ax, xs[0], y, w, h, "E2: sparse start",
        "each agent starts with\n$\\approx$25% of the features,\nfavouring those with\nhigh mutual information".replace("favouring", "favoring"),
        E_COL)
    box(ax, xs[1], y, w, h, "Binary optimizer",
        "unchanged search\n\nGA, PSO, GWO,\nDBO, SO, WO", INK2)
    box(ax, xs[2], y, w, h, "E3: pruning",
        "drop features from the\nbest solution, lowest\nmutual information first;\nkeep if not worse", E_COL)
    arrow(ax, xs[0] + w + 0.008, xs[1] - 0.008, y + h / 2)
    arrow(ax, xs[1] + w + 0.008, xs[2] - 0.008, y + h / 2)

    # One budget bar: search >= 90 %, pruning <= 10 %.
    by, bh = 0.10, 0.075
    ax.add_patch(Rectangle((0.0, by), 0.90, bh, fc="#BFBFBF", ec="white", lw=1.5))
    ax.add_patch(Rectangle((0.90, by), 0.10, bh, fc=E_COL, ec="white", lw=1.5))
    ax.text(0.45, by + bh / 2, "search", ha="center", va="center", fontsize=7, color=INK)
    ax.text(0.95, by + bh / 2, "E3", ha="center", va="center", fontsize=7, color="white",
            fontweight="bold")
    ax.text(0.0, by - 0.035, "One shared budget of 2,000 fitness evaluations; E3 uses at most 10%",
            fontsize=7, color=INK2, va="top")


def right_panel(ax, rows):
    rows = rows[::-1]  # GA at the top
    ys = range(len(rows))
    for y, r in zip(ys, rows):
        ax.plot([r["lo"], r["hi"]], [y, y], color=r["colour"], lw=1.0, alpha=0.55,
                solid_capstyle="round", zorder=2)
        ax.barh(y, r["mean"], height=0.56, color=r["colour"], zorder=3)
        ax.text(r["hi"] + 2.5, y, f"{r['mean']:.0f}%", va="center", fontsize=7.5,
                fontweight="bold", color=INK)
        ax.text(101, y, f"{r['both']}/{r['n']}", va="center", ha="right", fontsize=7.5,
                color=INK)
    ax.set_yticks(list(ys), [r["label"] for r in rows])
    ax.set_xlim(-6, 101)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_xticklabels(["0", "25", "50", "75%"])
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", length=2, labelsize=7)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.text(1.0, 1.03, "no MCC loss*", transform=ax.transAxes, fontsize=6.8,
            color=INK2, va="bottom", ha="right")


def main() -> None:
    rows = summary()
    for r in rows:
        print(f"{r['label']:4s} mean {r['mean']:5.1f}%  range {r['lo']:5.1f}..{r['hi']:5.1f}  both {r['both']}/{r['n']}")
    fig = plt.figure(figsize=(7.4, 3.1))
    left = fig.add_axes((0.015, 0.13, 0.56, 0.83))
    right = fig.add_axes((0.65, 0.20, 0.33, 0.62))
    left_panel(left)
    right_panel(right, rows)
    # Titles in figure coordinates so both panels share one baseline.
    fig.text(0.60, 0.943, "Fewer features at near-unchanged MCC", fontsize=9.5,
             fontweight="bold", va="top")
    fig.text(0.60, 0.875, "Reduction in selected features (bar: mean; line: range)",
             fontsize=6.8, color=INK2, va="top")
    fig.text(0.015, 0.035,
             "Six optimizers, six phishing datasets, ten paired runs each.   "
             "*Significantly fewer features and no significant MCC loss (Holm-corrected Wilcoxon).",
             fontsize=6.8, color=INK2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)
    if PAPER.exists():
        shutil.copy(OUT, PAPER / OUT.name)
        shutil.copy(OUT.with_suffix(".png"), PAPER / OUT.with_suffix(".png").name)
    print(f"wrote {OUT} and .png")


if __name__ == "__main__":
    main()
