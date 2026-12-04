"""Feature-selection stability across runs."""
from __future__ import annotations

from itertools import combinations

import numpy as np

N_BOOT = 1000


def _phi(m: np.ndarray):
    """Nogueira Phi of an (M, D) 0/1 matrix, or None if the denominator is zero."""
    M, D = m.shape
    p = m.mean(axis=0)
    s2 = M / (M - 1) * p * (1 - p)
    kbar = m.sum(axis=1).mean()
    denom = (kbar / D) * (1 - kbar / D)
    if denom == 0:
        return None
    return 1.0 - s2.mean() / denom


def nogueira(masks) -> tuple[float, float, float]:
    """Nogueira stability (Phi, ci_lo, ci_hi); CI = 2.5/97.5 percentiles of 1,000 row bootstraps."""
    m = np.asarray(masks).astype(float)
    if m.ndim != 2 or m.shape[0] < 2:
        raise ValueError("nogueira needs at least 2 runs (rows)")
    phi = _phi(m)
    if phi is None:  # every run selects all or none
        phi = 1.0 if (m == m[0]).all() else float("nan")
        return phi, phi, phi
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        v = _phi(m[rng.integers(0, len(m), len(m))])
        if v is not None:
            boots.append(v)
    if not boots:
        return phi, phi, phi
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(phi), float(lo), float(hi)


def mean_pairwise_jaccard(masks) -> float:
    """Mean Jaccard similarity over all row pairs (empty union counts as 1.0)."""
    m = np.asarray(masks).astype(bool)
    if m.shape[0] < 2:
        raise ValueError("need at least 2 runs (rows)")
    vals = []
    for a, b in combinations(m, 2):
        union = (a | b).sum()
        vals.append(1.0 if union == 0 else (a & b).sum() / union)
    return float(np.mean(vals))
