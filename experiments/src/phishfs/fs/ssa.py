"""Binary Salp Swarm Algorithm (Mirjalili et al. 2017) in continuous space.

c1 = 2 * exp(-(4 tau)^2).  Food F is the best-ever position; the first half of
the population (by index) are leaders, the rest followers.
"""
from __future__ import annotations

import numpy as np


def ssa_c1(tau: float) -> float:
    return 2.0 * np.exp(-(4.0 * tau) ** 2)


def optimize(obj, rng: np.random.Generator, pop_size: int) -> None:
    dim, lb, ub = obj.dim, obj.lb, obj.ub
    X = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.full(pop_size, np.nan)  # NaN = position changed, needs evaluation
    food = X[0].copy()
    food_fit = np.inf

    while True:
        obj.tick()
        tau = obj.progress

        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = obj(X[i])
                if fit[i] < food_fit:
                    food_fit = fit[i]
                    food = X[i].copy()

        c1 = ssa_c1(tau)
        old = X.copy()
        for i in range(pop_size):
            if i < pop_size / 2:
                c2 = rng.random(dim)
                c3 = rng.random(dim)
                step = c1 * ((ub - lb) * c2 + lb)
                new = np.where(c3 >= 0.5, food + step, food - step)
            else:
                new = (X[i] + X[i - 1]) / 2.0
            X[i] = np.clip(new, lb, ub)
        changed = np.any(X != old, axis=1)
        fit[changed] = np.nan
