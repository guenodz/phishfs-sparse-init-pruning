"""Binary Whale Optimization Algorithm (Mirjalili & Lewis 2016) in continuous space.

a = 2 * (1 - tau), b = 1, spiral probability 0.5.  X* is the best-ever position;
whales are updated sequentially in place (as in the reference implementation).
"""
from __future__ import annotations

import numpy as np

B = 1.0


def woa_a(tau: float) -> float:
    return 2.0 * (1.0 - tau)


def optimize(obj, rng: np.random.Generator, pop_size: int) -> None:
    dim, lb, ub = obj.dim, obj.lb, obj.ub
    X = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.full(pop_size, np.nan)  # NaN = position changed, needs evaluation
    best = X[0].copy()
    best_fit = np.inf

    while True:
        obj.tick()
        tau = obj.progress

        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = obj(X[i])
                if fit[i] < best_fit:
                    best_fit = fit[i]
                    best = X[i].copy()

        a = woa_a(tau)
        old = X.copy()
        for i in range(pop_size):
            A = 2.0 * a * rng.random() - a
            C = 2.0 * rng.random()
            p = rng.random()
            l = rng.uniform(-1.0, 1.0)
            if p < 0.5:
                if abs(A) < 1.0:
                    new = best - A * np.abs(C * best - X[i])
                else:
                    X_rand = X[rng.integers(pop_size)]
                    new = X_rand - A * np.abs(C * X_rand - X[i])
            else:
                new = (np.abs(best - X[i]) * np.exp(B * l) * np.cos(2.0 * np.pi * l)
                       + best)
            X[i] = np.clip(new, lb, ub)
        changed = np.any(X != old, axis=1)
        fit[changed] = np.nan
