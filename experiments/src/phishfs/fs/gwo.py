"""Binary Grey Wolf Optimizer (Mirjalili et al. 2014) in continuous space.

alpha/beta/delta are the three best positions found so far (best-ever, updated
from every evaluation).  a = 2 * (1 - tau).
"""
from __future__ import annotations

import numpy as np


def gwo_a(tau: float) -> float:
    return 2.0 * (1.0 - tau)


def apply_prune(leaders: list[tuple[float, np.ndarray]], removed: np.ndarray,
                new_f: float) -> list[tuple[float, np.ndarray]]:
    """E3' write-back: return new (alpha, beta, delta) leaders (best first).  The new alpha
    is the old alpha with ``removed`` features at -6 and fitness ``new_f``; any of beta/delta
    exactly equal (``np.array_equal``) to the old alpha becomes a copy of it too.  The three
    are then re-sorted by fitness (stable: ties keep alpha first).  ``leaders`` and its
    arrays are not modified."""
    old_alpha = leaders[0][1]
    new_alpha = old_alpha.copy()
    new_alpha[removed] = -6.0
    out = [(new_f, new_alpha.copy()) if np.array_equal(pos, old_alpha) else (f, pos.copy())
           for f, pos in leaders]
    out.sort(key=lambda t: t[0])
    return out


def optimize(obj, rng: np.random.Generator, pop_size: int,
             init_positions: np.ndarray | None = None, pruner=None) -> None:
    """``init_positions`` (pop_size x dim, E2') replaces the uniform initial positions (no
    random draw is made for them).  ``pruner`` (E3', ``enhance.Pruner``) acts on the best-ever
    mask after each iteration's evaluations and leader updates; ``improved`` = the best-ever
    fitness is strictly below its value after the previous pruner call (always on the first
    call).  An accepted prune (fitness not worse, mask changed) is written back into alpha
    (and any of beta/delta equal to it) by ``apply_prune``, which re-sorts the leaders; the
    current wolf positions are untouched.  With both None the behaviour is plain GWO."""
    dim, lb, ub = obj.dim, obj.lb, obj.ub
    if init_positions is None:
        X = rng.uniform(lb, ub, size=(pop_size, dim))
    else:
        X = np.array(init_positions, dtype=float, copy=True)
        if X.shape != (pop_size, dim):
            raise ValueError(f"init_positions shape {X.shape} != ({pop_size}, {dim})")
    fit = np.full(pop_size, np.nan)  # NaN = position changed, needs evaluation
    leaders: list[tuple[float, np.ndarray]] = []  # up to 3, best first
    last_best = None
    iteration = 0

    while True:
        obj.tick()
        tau = obj.progress

        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = obj(X[i])
                if len(leaders) < 3 or fit[i] < leaders[-1][0]:
                    leaders.append((float(fit[i]), X[i].copy()))
                    leaders.sort(key=lambda t: t[0])
                    del leaders[3:]

        if pruner is not None:
            problem = obj.problem
            improved = last_best is None or problem.best_fitness < last_best
            old_mask = problem.best_mask
            new_mask, new_f = pruner.maybe_prune(
                old_mask, problem.best_fitness, improved, iteration)
            new_mask = np.asarray(new_mask, dtype=bool)
            if new_f <= problem.best_fitness and not np.array_equal(new_mask, old_mask):
                # alpha is the position whose evaluation produced problem.best_mask (until
                # a write-back replaces it); the removal is written back into it.
                leaders = apply_prune(leaders, old_mask & ~new_mask, new_f)
            last_best = problem.best_fitness
        iteration += 1

        a = gwo_a(tau)
        new_X = np.empty_like(X)
        for i in range(pop_size):
            acc = np.zeros(dim)
            for _, lead in leaders:
                A = 2.0 * a * rng.random(dim) - a
                C = 2.0 * rng.random(dim)
                acc += lead - A * np.abs(C * lead - X[i])
            new_X[i] = acc / len(leaders)
        new_X = np.clip(new_X, lb, ub)
        changed = np.any(new_X != X, axis=1)
        fit[changed] = np.nan
        X = new_X
