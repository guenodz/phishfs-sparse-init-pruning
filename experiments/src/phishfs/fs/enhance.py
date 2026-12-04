"""Enhancement primitives shared by the proposed method's variants.

E1  ``v_flip``           probabilistic bit-flip transfer driven by the position step.
E2  ``sparse_init_masks`` MI-rank-weighted sparse initial population.
E3  ``Pruner``           budget-capped greedy backward pruning of the incumbent.

All evaluations go through ``FSProblem.evaluate`` so budget accounting is shared.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif

from phishfs.fs.framework import FSProblem

P_MIN = 0.01
P_MAX = 0.95


def mi_scores(X_fit: np.ndarray, y_fit: np.ndarray, seed: int) -> np.ndarray:
    """Mutual information of each feature with the label (fit split only)."""
    return mutual_info_classif(X_fit, y_fit, random_state=seed)


def v_flip(mask: np.ndarray, dx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """E1: flip bit j independently with probability |tanh(dx_j)|.

    An empty result is repaired by setting one bit chosen uniformly. Returns a
    new array; ``mask`` is not modified.
    """
    mask = np.asarray(mask, dtype=bool)
    D = mask.shape[0]
    flips = rng.random(D) < np.abs(np.tanh(np.asarray(dx, dtype=float)))
    out = mask ^ flips
    if not out.any():
        out[rng.integers(D)] = True
    return out


def inclusion_probs(scores: np.ndarray, rho: float) -> np.ndarray:
    """E2 inclusion probabilities p_j = clip(c * (D - r_j + 1), 0.01, 0.95).

    r_j is the MI rank (1 = highest, ties broken by index via a stable sort).
    The scale c is found by bisection so that sum(p) = rho * D, with the target
    clamped to the attainable range [0.01 D, 0.95 D].
    """
    scores = np.asarray(scores, dtype=float)
    D = scores.shape[0]
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(D, dtype=float)
    ranks[order] = np.arange(1, D + 1)
    w = D - ranks + 1.0  # in [1, D]
    target = min(max(rho * D, P_MIN * D), P_MAX * D)

    def total(c: float) -> float:
        return float(np.clip(c * w, P_MIN, P_MAX).sum())

    lo, hi = 0.0, P_MAX  # total(0) = 0.01 D, total(0.95) = 0.95 D since w >= 1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return np.clip(0.5 * (lo + hi) * w, P_MIN, P_MAX)


def sparse_init_masks(scores: np.ndarray, rho: float, n: int,
                      rng: np.random.Generator) -> np.ndarray:
    """E2: n initial masks with bit j ~ Bernoulli(p_j); empty rows get one bit
    drawn with probability proportional to p."""
    p = inclusion_probs(scores, rho)
    D = p.shape[0]
    masks = rng.random((n, D)) < p
    for i in np.flatnonzero(~masks.any(axis=1)):
        masks[i, rng.choice(D, p=p / p.sum())] = True
    return masks


class Pruner:
    """E3: greedy backward elimination of the incumbent under a budget share.

    Trigger: an improvement at least ``every`` iterations after the last
    improvement-triggered call, plus one call the first time
    ``problem.progress >= late_tau``. Each call tries removing the selected
    features in ascending-MI order (fixed at call start), at most ``per_call``
    evaluations, accepting a removal when fitness does not get worse. Total
    pruning evaluations never exceed ``int(share * problem.budget)``.
    """

    def __init__(self, problem: FSProblem, scores: np.ndarray, share: float,
                 every: int = 5, per_call: int = 10, late_tau: float = 0.95):
        self.problem = problem
        self.scores = np.asarray(scores, dtype=float)
        self.share = share
        self.every = every
        self.per_call = per_call
        self.late_tau = late_tau
        self.used = 0
        self.cap = int(share * problem.budget)
        self.last_iter = -float("inf")
        self.late_done = False

    def maybe_prune(self, mask: np.ndarray, fitness: float, improved: bool,
                    iteration: int) -> tuple[np.ndarray, float]:
        if not self.late_done and self.problem.progress >= self.late_tau:
            self.late_done = True
            return self._call(mask, fitness)
        if improved and iteration - self.last_iter >= self.every:
            self.last_iter = iteration
            return self._call(mask, fitness)
        return mask, fitness

    def _call(self, mask: np.ndarray, fitness: float) -> tuple[np.ndarray, float]:
        mask = np.array(mask, dtype=bool, copy=True)
        selected = np.flatnonzero(mask)
        candidates = selected[np.argsort(self.scores[selected], kind="stable")]
        n_evals = 0
        for j in candidates:
            if n_evals >= self.per_call or self.used >= self.cap or mask.sum() <= 1:
                break
            trial = mask.copy()
            trial[j] = False
            self.used += 1
            n_evals += 1
            f = self.problem.evaluate(trial)
            if f <= fitness:
                mask, fitness = trial, f
        return mask, fitness
