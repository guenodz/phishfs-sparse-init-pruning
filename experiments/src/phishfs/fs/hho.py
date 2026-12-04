"""Binary Harris Hawks Optimization (Heidari et al. 2019) on a continuous objective.

The optimizer relies only on the ContinuousObjective protocol (``dim, lb, ub,
progress, tick(), __call__``) and never catches BudgetExhausted: it runs until the
objective raises it.  The best solution is tracked by the objective itself.
"""
from __future__ import annotations

from math import gamma, pi, sin

import numpy as np


class EnergySchedule:
    """Escaping-energy schedule: E = energy(E0, tau)."""

    def energy(self, E0: float, tau: float) -> float:
        raise NotImplementedError

    def observe(self, best_fitness: float) -> None:
        """Called once per iteration with the rabbit's fitness (no-op by default)."""


class LinearEnergy(EnergySchedule):
    """Original HHO schedule: E = 2 * E0 * (1 - tau)."""

    def energy(self, E0: float, tau: float) -> float:
        return 2.0 * E0 * (1.0 - tau)


def levy(dim: int, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    """Levy flight step, 0.01 * u / |v|^(1/beta) (Heidari's form)."""
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.standard_normal(dim) * sigma
    v = rng.standard_normal(dim)
    return 0.01 * u / np.abs(v) ** (1 / beta)


def optimize(obj, rng: np.random.Generator, pop_size: int,
             schedule: EnergySchedule | None = None) -> None:
    schedule = schedule if schedule is not None else LinearEnergy()
    dim, lb, ub = obj.dim, obj.lb, obj.ub
    X = rng.uniform(lb, ub, size=(pop_size, dim))
    rabbit = X[0].copy()
    rabbit_fit = float("inf")
    fit = np.full(pop_size, np.nan)  # NaN = position changed, needs evaluation

    while True:
        obj.tick()
        tau = obj.progress

        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = obj(X[i])
            if fit[i] < rabbit_fit:
                rabbit_fit = fit[i]
                rabbit = X[i].copy()
        schedule.observe(rabbit_fit)

        X_m = X.mean(axis=0)
        for i in range(pop_size):
            E0 = rng.uniform(-1.0, 1.0)
            E = schedule.energy(E0, tau)
            J = 2.0 * (1.0 - rng.random())
            absE = abs(E)

            known = None  # fitness of `new` when it has already been paid for
            if absE >= 1.0:  # exploration
                q = rng.random()
                if q >= 0.5:
                    X_rand = X[rng.integers(pop_size)]
                    r1, r2 = rng.random(), rng.random()
                    new = X_rand - r1 * np.abs(X_rand - 2.0 * r2 * X[i])
                else:
                    r3, r4 = rng.random(), rng.random()
                    new = (rabbit - X_m) - r3 * (lb + r4 * (ub - lb))
            else:  # exploitation
                r = rng.random()
                if r >= 0.5:
                    if absE >= 0.5:  # soft besiege
                        new = (rabbit - X[i]) - E * np.abs(J * rabbit - X[i])
                    else:  # hard besiege
                        new = rabbit - E * np.abs(rabbit - X[i])
                else:  # progressive rapid dives
                    base = X[i] if absE >= 0.5 else X_m
                    Y = np.clip(rabbit - E * np.abs(J * rabbit - base), lb, ub)
                    Z = np.clip(Y + rng.random(dim) * levy(dim, rng), lb, ub)
                    fY = obj(Y)
                    if fY < fit[i]:
                        new, known = Y, fY  # accepted: keep the score just paid for
                    else:
                        fZ = obj(Z)
                        if fZ < fit[i]:
                            new, known = Z, fZ
                        else:
                            new, known = X[i], fit[i]  # failed dive: nothing changes
            new = np.clip(new, lb, ub)
            if known is not None:
                fit[i] = known
            elif not np.array_equal(new, X[i]):
                fit[i] = np.nan  # exploration / besiege moved the hawk: re-score it
            X[i] = new
