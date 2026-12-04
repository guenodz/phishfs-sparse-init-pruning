"""Non-metaheuristic baselines: MI filter, L1-LR embedded selection, all features.

k (MI) and C (L1-LR) are chosen on the SAME fitness F = alpha*err + (1-alpha)*|S|/D
through ``FSProblem.evaluate``; only the search strategy differs from the
metaheuristics. Candidates are evaluated in a fixed order, so among fitness ties
the first-evaluated candidate wins (FSProblem keeps strictly-better only).
"""
from __future__ import annotations

import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression

from phishfs.fs.framework import FSProblem


def _l1_kwargs() -> dict:
    """Pure-L1 spec; scikit-learn >= 1.8 deprecates ``penalty`` in favour of l1_ratio."""
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    return {"l1_ratio": 1} if (major, minor) >= (1, 8) else {"penalty": "l1"}


def all_features(D: int) -> np.ndarray:
    return np.ones(D, dtype=bool)


def mi_select(problem: FSProblem, X_fit: np.ndarray, y_fit: np.ndarray,
              seed: int, k_step: int = 5) -> None:
    """Evaluate top-k MI features for k = k_step, 2*k_step, ... < D, then k = D."""
    D = problem.n_features
    scores = mutual_info_classif(X_fit, y_fit, random_state=seed)
    order = np.argsort(-scores, kind="stable")
    ks = list(range(k_step, D, k_step)) + [D]
    for k in ks:
        mask = np.zeros(D, dtype=bool)
        mask[order[:k]] = True
        problem.evaluate(mask)


def l1_select(problem: FSProblem, X_fit: np.ndarray, y_fit: np.ndarray,
              seed: int, Cs=np.logspace(-3, 1, 9)) -> None:
    """For each C ascending, keep the non-zero L1-LR coefficients as the mask."""
    seen: set[bytes] = set()
    for C in sorted(float(c) for c in Cs):
        clf = LogisticRegression(solver="liblinear", C=C, max_iter=2000,
                                 random_state=seed, **_l1_kwargs())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_fit, y_fit)
        mask = clf.coef_.ravel() != 0
        if not mask.any():
            continue
        key = mask.tobytes()
        if key in seen:
            continue
        seen.add(key)
        problem.evaluate(mask)
