"""Hypothesis tests and effect sizes for the paper's claims."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

# Nemenyi critical values q_0.05 for k = 2..15 classifiers/methods: Demsar (2006) for k <= 10;
# 11..15 (phase 2 has 12 main methods, phase 3 has 15) are the studentized range
# q(0.95, k, inf) / sqrt(2), scipy.stats.studentized_range, which reproduces Demsar's values
# for k <= 10 to 3 decimals.
_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
        10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values in input order; NaNs stay NaN and are excluded from m."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    order = valid[np.argsort(p[valid], kind="stable")]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def wilcoxon_paired(x, y) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value.

    NaN pairs are dropped; fewer than one pair gives NaN; all-zero differences give 1.0
    without calling scipy (which raises on them).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 1:
        return float("nan")
    if np.all(x - y == 0):
        return 1.0
    with warnings.catch_warnings():
        # scipy warns about ties / zero differences / small samples; the p-value is still valid.
        warnings.simplefilter("ignore", UserWarning)
        return float(sps.wilcoxon(x, y).pvalue)


def a12(x, y) -> float:
    """Vargha-Delaney A12 = P(X > Y) + 0.5 P(X = Y) over all pairs."""
    x = np.asarray(x, dtype=float)[:, None]
    y = np.asarray(y, dtype=float)[None, :]
    return float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def average_ranks(table: pd.DataFrame) -> pd.Series:
    """Mean rank per method over datasets (rank 1 = highest score, ties averaged)."""
    ranks = np.vstack([sps.rankdata(-row, method="average")
                       for row in table.to_numpy(dtype=float)])
    return pd.Series(ranks.mean(axis=0), index=table.columns)


def friedman(table: pd.DataFrame) -> tuple[float, float]:
    """Friedman chi-square test across methods (columns) over datasets (rows)."""
    n_datasets, n_methods = table.shape
    if n_methods < 3 or n_datasets < 2:
        raise ValueError(f"friedman needs >=3 methods and >=2 datasets, got {table.shape}")
    res = sps.friedmanchisquare(*table.T.values)
    return float(res.statistic), float(res.pvalue)


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference q * sqrt(k(k+1)/(6n)) for k methods over n datasets."""
    if alpha != 0.05:
        raise ValueError("only alpha=0.05 is tabulated")
    if k not in _Q05:
        raise ValueError(f"k must be in 2..15, got {k}")
    return float(_Q05[k] * np.sqrt(k * (k + 1) / (6 * n)))
