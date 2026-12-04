"""Binary genetic algorithm on bitstrings (standard formulation).

Tournament selection (k=3, with replacement), uniform crossover (p_c=0.9),
bit-flip mutation (p_m=1/D), elitism of 1.  Empty masks are repaired by setting
one random bit.  Like every optimizer here it never catches BudgetExhausted.
"""
from __future__ import annotations

import numpy as np

TOURNAMENT_K = 3
CROSSOVER_P = 0.9


def mutation_rate(n_features: int) -> float:
    return 1.0 / n_features


def _repair(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if not mask.any():
        mask[rng.integers(len(mask))] = True
    return mask


def init_population(rng: np.random.Generator, pop_size: int, dim: int) -> np.ndarray:
    pop = rng.random((pop_size, dim)) < 0.5
    for row in pop:
        _repair(row, rng)
    return pop


def make_child(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
               p_c: float = CROSSOVER_P, p_m: float | None = None) -> np.ndarray:
    """Uniform crossover with prob p_c (else copy of p1), bit-flip mutation, repair."""
    dim = len(p1)
    p_m = mutation_rate(dim) if p_m is None else p_m
    if rng.random() < p_c:
        child = np.where(rng.random(dim) < 0.5, p1, p2)
    else:
        child = p1.copy()
    child = np.logical_xor(child, rng.random(dim) < p_m)
    return _repair(child, rng)


def _tournament(fit: np.ndarray, rng: np.random.Generator, k: int = TOURNAMENT_K) -> int:
    cand = rng.integers(len(fit), size=k)
    return int(cand[np.argmin(fit[cand])])


def optimize(problem, rng: np.random.Generator, pop_size: int,
             init_masks: np.ndarray | None = None, pruner=None) -> None:
    """Run the GA until the budget is spent.

    ``init_masks`` (pop_size x D, E2) replaces the Bernoulli(0.5) initial population
    (no random draw is made for it). ``pruner`` (E3, ``enhance.Pruner``) runs on the
    generation's best individual after every evaluation round; ``improved`` is True
    when that best is strictly below the previous generation's best (always in the
    first one). A pruned mask whose fitness is not worse and that differs from the
    best individual replaces its mask and stored fitness, so it is the elite carried
    forward. With both None the behaviour is that of the plain GA.
    """
    if init_masks is None:
        pop = init_population(rng, pop_size, problem.n_features)
    else:
        pop = np.array(init_masks, dtype=bool, copy=True)
        if pop.shape != (pop_size, problem.n_features):
            raise ValueError(f"init_masks shape {pop.shape} != "
                             f"({pop_size}, {problem.n_features})")
    fit = np.full(pop_size, np.nan)  # NaN = not yet evaluated
    last_best = None
    iteration = 0

    while True:
        problem.tick()
        for i in range(pop_size):
            if np.isnan(fit[i]):
                fit[i] = problem.evaluate(pop[i])

        elite = int(np.argmin(fit))
        if pruner is not None:
            f = float(fit[elite])
            improved = last_best is None or f < last_best
            new_mask, new_f = pruner.maybe_prune(pop[elite].copy(), f, improved, iteration)
            new_mask = np.asarray(new_mask, dtype=bool)
            if new_f <= f and not np.array_equal(new_mask, pop[elite]):
                pop[elite] = new_mask
                fit[elite] = new_f
            last_best = float(fit[elite])
        iteration += 1

        new_pop = np.empty_like(pop)
        new_fit = np.full(pop_size, np.nan)
        new_pop[0] = pop[elite]
        new_fit[0] = fit[elite]
        for j in range(1, pop_size):
            a, b = _tournament(fit, rng), _tournament(fit, rng)
            child = make_child(pop[a], pop[b], rng)
            new_pop[j] = child
        pop, fit = new_pop, new_fit
