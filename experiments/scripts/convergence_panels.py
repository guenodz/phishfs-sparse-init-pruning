"""Publication convergence figure: plain vs enhanced best-so-far fitness, one panel per optimizer.

One row per dataset, one column per optimizer. In each panel the plain optimizer (grey, dashed)
and its enhanced version (colour, solid) are drawn as the mean best-so-far fitness over the ten
paired runs with a +-1 standard-deviation band. The y-axis is shared within a row so that the
optimizers can be compared on a dataset.

Run from experiments/:  uv run --locked python scripts/convergence_panels.py [dataset ...]
Default datasets: hannousse2021 vrbancic2020. Writes results_confirm/figures/convergence_panels.pdf
(and copies it to ../paper/figures/).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from phishfs.analysis.common import dataset_label  # noqa: E402
from phishfs.analysis.load import load_histories  # noqa: E402

RES = Path("results_confirm")
OUT = RES / "figures" / "convergence_panels.pdf"
PAPER = Path("../paper/figures/convergence_panels.pdf")
ALPHA = 0.99
BUDGET = 2000
GRID = np.arange(0, BUDGET + 1, 10)

# (label, plain id, enhanced id, colour) -- Okabe-Ito palette, colour-blind safe.
OPTIMIZERS = [
    ("GA", "ga", "ga_e@r0.25_s0.10", "#E69F00"),
    ("PSO", "bpso", "bpso_e23@r0.25_s0.10", "#56B4E9"),
    ("GWO", "bgwo", "bgwo_e23@r0.25_s0.10", "#009E73"),
    ("DBO", "dbo_plain", "dbo_e23@r0.25_s0.10", "#D55E00"),
    ("SO", "so_plain", "so_e23@r0.25_s0.10", "#0072B2"),
    ("WO", "wo_plain", "wo_e23@r0.25_s0.10", "#CC79A7"),
]
PLAIN_COLOUR = "#4D4D4D"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
    "ytick.direction": "out", "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False,
})


def curves(runs) -> np.ndarray:
    """Best-so-far fitness of each run on GRID (step function, NaN before the first log)."""
    out = []
    for h in runs:
        h = np.asarray(h, dtype=float).reshape(-1, 2)
        idx = np.searchsorted(h[:, 0], GRID, side="right") - 1
        out.append(np.where(idx >= 0, h[np.clip(idx, 0, None), 1], np.nan))
    return np.vstack(out)


def mean_std(c: np.ndarray):
    """Mean and std over runs, only where every run has logged (avoids a biased start)."""
    ok = ~np.isnan(c).any(axis=0)
    m = np.full(c.shape[1], np.nan)
    s = np.full(c.shape[1], np.nan)
    m[ok] = c[:, ok].mean(axis=0)
    s[ok] = c[:, ok].std(axis=0, ddof=1)
    return m, s


def main(datasets: list[str]) -> None:
    hist = load_histories(RES, "main")
    nrow, ncol = len(datasets), len(OPTIMIZERS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.45 * nrow + 0.55),
                             sharex=True, sharey="row", squeeze=False)
    for r, ds in enumerate(datasets):
        for c, (label, plain, enh, colour) in enumerate(OPTIMIZERS):
            ax = axes[r, c]
            for mid, col, ls, z in ((plain, PLAIN_COLOUR, (0, (4, 2)), 2), (enh, colour, "-", 3)):
                m, s = mean_std(curves(hist[(ds, mid, ALPHA)]))
                ax.fill_between(GRID, m - s, m + s, color=col, alpha=0.14, lw=0, zorder=z - 1)
                ax.plot(GRID, m, color=col, ls=ls, lw=1.1, zorder=z)
            ax.set_xlim(0, BUDGET)
            ax.set_xticks([0, 500, 1000, 1500, 2000])
            ax.set_xticklabels(["0", "", "1", "", "2"])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color="#E0E0E0", lw=0.4, zorder=0)
            if r == 0:
                ax.set_title(label, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(f"{dataset_label(ds)}\nBest-so-far fitness")
        # Clip the y-range to the informative part: the first evaluations are much worse.
        finals = []
        for _, plain, enh, _ in OPTIMIZERS:
            for mid in (plain, enh):
                m, s = mean_std(curves(hist[(ds, mid, ALPHA)]))
                finals.append((np.nanmin(m - s), m[GRID == 200][0] + s[GRID == 200][0]))
        lo = min(f[0] for f in finals)
        hi = max(f[1] for f in finals)
        pad = 0.04 * (hi - lo)
        axes[r, 0].set_ylim(lo - pad, hi + pad)

    handles = [Line2D([], [], color=PLAIN_COLOUR, ls=(0, (4, 2)), lw=1.1, label="Plain"),
               Line2D([], [], color="black", ls="-", lw=1.1,
                      label="Enhanced (E2 + E3)"),
               Patch(facecolor="#808080", alpha=0.3, lw=0, label=r"$\pm 1$ s.d. over 10 runs")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.8)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.045, 1, 0.93), w_pad=0.8, h_pad=0.9)
    fig.supxlabel(r"Fitness evaluations ($\times 10^3$)", y=0.0, fontsize=8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    if PAPER.parent.exists():
        shutil.copy(OUT, PAPER)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["hannousse2021", "vrbancic2020"])
