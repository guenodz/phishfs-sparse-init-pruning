"""Binary PSO in continuous space (Kennedy & Eberhart; inertia-weight form).

Positions are mapped to bits by the shared S-shaped transfer inside the
ContinuousObjective.  w = 0.9 - 0.5*tau, c1 = c2 = 2, |v| <= 6, x in [lb, ub].
"""
from __future__ import annotations

import numpy as np

C1 = C2 = 2.0
V_MAX = 6.0


def pso_inertia(tau: float) -> float:
    return 0.9 - 0.5 * tau


def apply_prune(pbest: np.ndarray, pbest_fit: np.ndarray, gbest: np.ndarray,
                removed: np.ndarray, new_f: float) -> np.ndarray:
    """E3' write-back: return the new gbest (``gbest`` with ``removed`` features at -6)
    and, in place, replace every ``pbest`` row exactly equal to the old ``gbest`` by it
    (stored fitness ``new_f``). Rows that merely resemble gbest are left alone."""
    new_gbest = gbest.copy()
    new_gbest[removed] = -6.0
    same = np.array([np.array_equal(row, gbest) for row in pbest])
    pbest[same] = new_gbest
    pbest_fit[same] = new_f
    return new_gbest


def optimize(obj, rng: np.random.Generator, pop_size: int,
             init_positions: np.ndarray | None = None, pruner=None) -> None:
    """``init_positions`` (pop_size x dim, E2') replaces the uniform initial positions
    (no random draw is made for them; velocities still start at 0).  ``pruner`` (E3',
    ``enhance.Pruner``) acts on the best-ever mask after each iteration's evaluations and
    pbest/gbest updates; ``improved`` = the best-ever fitness is strictly below its value
    after the previous pruner call (always on the first call).  An accepted prune (fitness
    not worse, mask changed) is written back by ``apply_prune``; current positions and
    velocities are untouched.  With both None the behaviour is that of plain PSO."""
    dim, lb, ub = obj.dim, obj.lb, obj.ub
    if init_positions is None:
        X = rng.uniform(lb, ub, size=(pop_size, dim))
    else:
        X = np.array(init_positions, dtype=float, copy=True)
        if X.shape != (pop_size, dim):
            raise ValueError(f"init_positions shape {X.shape} != ({pop_size}, {dim})")
    last_best = None
    iteration = 0
    V = np.zeros((pop_size, dim))
    fit = np.full(pop_size, np.nan)  # NaN = position changed, needs evaluation
    pbest = X.copy()
    pbest_fit = np.full(pop_size, np.inf)
    gbest = X[0].copy()
    gbest_fit = np.inf

    while True:
        obj.tick()
        tau = obj.progress

        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = obj(X[i])
                if fit[i] < pbest_fit[i]:
                    pbest_fit[i] = fit[i]
                    pbest[i] = X[i]
                if fit[i] < gbest_fit:
                    gbest_fit = fit[i]
                    gbest = X[i].copy()

        if pruner is not None:
            problem = obj.problem
            improved = last_best is None or problem.best_fitness < last_best
            old_mask = problem.best_mask
            new_mask, new_f = pruner.maybe_prune(
                old_mask, problem.best_fitness, improved, iteration)
            new_mask = np.asarray(new_mask, dtype=bool)
            if new_f <= problem.best_fitness and not np.array_equal(new_mask, old_mask):
                # gbest is the position whose evaluation produced problem.best_mask (until
                # a write-back replaces it); the removal is written back into it.
                gbest = apply_prune(pbest, pbest_fit, gbest, old_mask & ~new_mask, new_f)
                gbest_fit = new_f
            last_best = problem.best_fitness
        iteration += 1

        w = pso_inertia(tau)
        r1 = rng.random((pop_size, dim))
        r2 = rng.random((pop_size, dim))
        V = w * V + C1 * r1 * (pbest - X) + C2 * r2 * (gbest - X)
        V = np.clip(V, -V_MAX, V_MAX)
        new_X = np.clip(X + V, lb, ub)
        changed = np.any(new_X != X, axis=1)
        fit[changed] = np.nan
        X = new_X
