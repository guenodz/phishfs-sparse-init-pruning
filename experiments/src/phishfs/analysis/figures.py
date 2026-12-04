"""PDF figures built from raw run records: convergence, ranks, alpha sweep, stability heatmaps."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phishfs.analysis.common import (DATASET_ORDER, DEFAULT_MAIN_METHODS,  # noqa: E402
                                     DEFAULT_REFERENCE, DOUBLE_COL_IN, SINGLE_COL_IN,
                                     apply_plot_style, dataset_label, method_label,
                                     method_style, metaheuristics, order)
from phishfs.config import DEFAULTS  # noqa: E402
from phishfs.analysis.compare import primary_rows  # noqa: E402

apply_plot_style()
GRID_POINTS = 200


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def step_interp(history, grid) -> np.ndarray:
    """Best-so-far as a step function of evaluations (forward fill); NaN before the first log."""
    h = np.asarray(history, dtype=float).reshape(-1, 2)
    idx = np.searchsorted(h[:, 0], np.asarray(grid, dtype=float), side="right") - 1
    out = h[np.clip(idx, 0, None), 1]
    return np.where(idx >= 0, out, np.nan)


def convergence_figure(histories: dict, dataset: str, alpha: float, main_methods=None,
                       reference=DEFAULT_REFERENCE):
    """Mean best-so-far fitness vs evaluations with a +-1 std band, one line per metaheuristic
    among the main methods (everything except the filters and All)."""
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    for m in metaheuristics(main_methods):
        runs = histories.get((dataset, m, alpha))
        if not runs:
            continue
        start = max(h[0, 0] for h in runs)
        end = max(h[-1, 0] for h in runs)
        grid = np.unique(np.linspace(start, end, GRID_POINTS).round())
        curves = np.vstack([step_interp(h, grid) for h in runs])
        mean = curves.mean(axis=0)
        std = curves.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
        color, marker, ls = method_style(m)
        ax.plot(grid, mean, color=color, ls=ls, marker=marker,
                markevery=max(1, len(grid) // 6), label=method_label(m, reference=reference))
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.15, lw=0)
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best-so-far fitness (mean ± 1 std)")
    ax.set_title(dataset_label(dataset))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(ncol=2, frameon=False)
    return fig


def cd_figure(summary: dict, reference=DEFAULT_REFERENCE):
    """Average-rank dot plot with the Nemenyi critical difference measured from the best rank."""
    ranks = summary["ranks"].sort_values()
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 0.25 * k + 1.0))
    y = np.arange(k)[::-1]
    cd = summary["cd"]
    if cd is not None:
        best = float(ranks.iloc[0])
        ax.axvspan(best, best + cd, color="#BBBBBB", alpha=0.35, lw=0)
    for yi, (m, r) in zip(y, ranks.items()):
        color, marker, _ = method_style(m)
        ax.plot([r], [yi], marker=marker, color=color, ls="none", markersize=6,
                markeredgecolor="black", markeredgewidth=0.5)
    ax.set_yticks(y, [method_label(m, reference=reference) for m in ranks.index])
    ax.set_xlim(0.5, max(k, 2) + 0.5)
    ax.set_xlabel("Average rank of mean test MCC (XGBoost); 1 = best")
    if summary["friedman"] is not None:
        stat, p = summary["friedman"]
        ax.set_title(f"Friedman χ² = {stat:.2f}, p = {p:.3g}, N = {summary['n']} datasets\n"
                     f"shaded: within the Nemenyi CD = {cd:.2f} of the best rank")
    else:
        ax.set_title(f"N = {summary['n']} datasets (too few for the Friedman test)")
    return fig


SWEEP_METRICS = {"mcc": "Test MCC (XGBoost)", "f1": "Test F1 (XGBoost)"}


def _sweep_points(df: pd.DataFrame, dataset: str, method: str, metric: str) -> pd.DataFrame:
    sub = df[(df["dataset"] == dataset) & (df["method"] == method)]
    return (sub.groupby("alpha")[["n_selected", metric]].agg(["mean", "std"])
            .sort_index())


_SWEEP_OFFSETS = [(4, 4), (4, -9), (4, 14), (4, -19)]  # annotation offsets, one per method


def alpha_sweep_figure(main_df: pd.DataFrame, sweep_df: pd.DataFrame, main_alpha: float,
                       metric: str = "mcc", sweep_methods=None, reference=DEFAULT_REFERENCE):
    """Mean selected features vs mean XGB metric (mcc or f1) per alpha, one panel per dataset.

    One series per method of sweep_methods (the config's sweep_methods).
    """
    sweep_methods = list(DEFAULTS["sweep_methods"] if sweep_methods is None else sweep_methods)
    main_df = primary_rows(main_df)
    main_df = main_df[np.isclose(main_df["alpha"], main_alpha)]
    df = pd.concat([primary_rows(sweep_df), main_df])
    df = df[df["method"].isin(sweep_methods)]
    datasets = order(primary_rows(sweep_df)["dataset"].unique(), DATASET_ORDER)
    ncols = min(3, len(datasets))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_IN, 2.3 * nrows + 0.4),
                             squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        for i, m in enumerate(sweep_methods):
            offset = _SWEEP_OFFSETS[i % len(_SWEEP_OFFSETS)]
            pts = _sweep_points(df, ds, m, metric)
            if pts.empty:
                continue
            color, marker, ls = method_style(m)
            ax.errorbar(pts[("n_selected", "mean")], pts[(metric, "mean")],
                        xerr=pts[("n_selected", "std")].fillna(0),
                        yerr=pts[(metric, "std")].fillna(0), color=color, marker=marker,
                        ls=ls, capsize=2, label=method_label(m, reference=reference))
            for a, row in pts.iterrows():
                ax.annotate(f"α={a:g}", (row[("n_selected", "mean")], row[(metric, "mean")]),
                            textcoords="offset points", xytext=offset, fontsize=6,
                            color=color)
        ax.set_title(dataset_label(ds))
        ax.set_xlabel("Selected features")
        ax.set_ylabel(SWEEP_METRICS[metric])
    for ax in list(axes.flat)[len(datasets):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Weighted-sum sweep (mean ± std over runs; each point is one α)")
    fig.tight_layout()
    return fig


def heatmap_figure(masks: dict, dataset: str, feature_names: list[str], alpha: float,
                   main_methods=None, reference=DEFAULT_REFERENCE):
    """Selection frequency, features (rows, by the reference's frequency) x methods (All omitted).

    None if the dataset has no selecting method.
    """
    main_methods = DEFAULT_MAIN_METHODS if main_methods is None else main_methods
    methods = [m for m in order({k[1] for k in masks if k[0] == dataset and
                                 np.isclose(k[2], alpha)}, main_methods)
               if m in main_methods and m != "all"]
    if not methods:
        return None
    freq = np.column_stack([masks[(dataset, m, alpha)].mean(axis=0) for m in methods])
    if reference in methods:
        rows = np.argsort(-freq[:, methods.index(reference)], kind="stable")
    else:
        rows = np.arange(len(feature_names))
    D = len(feature_names)
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, max(2.5, 0.13 * D + 1.2)))
    im = ax.imshow(freq[rows], aspect="auto", cmap="cividis", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(np.arange(D), [feature_names[i].replace("$", r"\$") for i in rows],
                  fontsize=5 if D > 40 else 6)
    ax.set_xticks(np.arange(len(methods)),
                  [method_label(m, reference=reference) for m in methods], rotation=60,
                  ha="right")
    ax.set_title(dataset_label(dataset))
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label="Selection frequency over runs")
    return fig
