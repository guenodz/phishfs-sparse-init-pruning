"""Shared FS problem: fitness, evaluation budget, cache and convergence history.

Optimizers only propose masks / continuous vectors; all accounting lives here so
that every method is charged identically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import expit


class BudgetExhausted(Exception):
    """Raised when evaluate() is called after the evaluation budget is spent."""


def s_transfer(x: np.ndarray) -> np.ndarray:
    """Sigmoid (S-shaped) transfer function T(x) = 1 / (1 + exp(-x))."""
    return expit(np.asarray(x, dtype=float))


def binarize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """bit = T(x) >= U(0,1); an all-zero mask is repaired by setting one random bit."""
    x = np.asarray(x, dtype=float)
    bits = s_transfer(x) >= rng.random(x.shape)
    if not bits.any():
        bits[rng.integers(len(x))] = True
    return bits


def fitness_value(err: float, n_sel: int, n_total: int, alpha: float) -> float:
    """F(S) = alpha * err + (1 - alpha) * |S| / D (minimized)."""
    return alpha * err + (1.0 - alpha) * n_sel / n_total


@dataclass
class FSResult:
    mask: np.ndarray
    fitness: float
    err: float
    n_selected: int
    n_evals: int
    history: list[tuple[int, float]]
    wall_time_s: float
    improvements: list[tuple[int, float]] = field(default_factory=list)


class ContinuousObjective:
    """Continuous view of an FSProblem: clip -> binarize (problem rng) -> evaluate."""

    def __init__(self, problem: "FSProblem", rng: np.random.Generator,
                 lb: float = -6.0, ub: float = 6.0):
        self.problem = problem
        self.rng = rng
        self.dim = problem.n_features
        self.lb = lb
        self.ub = ub

    @property
    def progress(self) -> float:
        return self.problem.progress

    def tick(self) -> None:
        self.problem.tick()

    def __call__(self, x: np.ndarray) -> float:
        x = np.clip(np.asarray(x, dtype=float), self.lb, self.ub)
        return self.problem.evaluate(binarize(x, self.rng))


class FSProblem:
    def __init__(self, err_fn: Callable[[np.ndarray], float], n_features: int,
                 alpha: float, budget: int, history_every: int = 20):
        self.err_fn = err_fn
        self.n_features = n_features
        self.alpha = alpha
        self.budget = budget
        self.history_every = history_every
        self.n_evals = 0
        self.best_mask: np.ndarray | None = None
        self.best_fitness = float("inf")
        self.best_err = float("inf")
        self.history: list[tuple[int, float]] = []
        # (n_evals, best_fitness) at every strict improvement; exact, unlike history
        self.improvements: list[tuple[int, float]] = []
        self._cache: dict[bytes, float] = {}

    @property
    def progress(self) -> float:
        return self.n_evals / self.budget

    def tick(self) -> None:
        """No-op: progress is driven by evaluations, not iterations."""

    def evaluate(self, mask: np.ndarray) -> float:
        if self.n_evals >= self.budget:
            raise BudgetExhausted(f"budget of {self.budget} evaluations spent")
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_features,):
            raise ValueError(
                f"mask shape {mask.shape} != ({self.n_features},)")
        if not mask.any():
            raise ValueError("empty mask")
        self.n_evals += 1
        key = mask.tobytes()
        err = self._cache.get(key)
        if err is None:
            err = float(self.err_fn(mask))
            self._cache[key] = err
        fit = fitness_value(err, int(mask.sum()), self.n_features, self.alpha)
        if fit < self.best_fitness:
            self.best_fitness = fit
            self.best_err = err
            self.best_mask = mask.copy()
            self.improvements.append((self.n_evals, fit))
        if self.n_evals % self.history_every == 0:
            self.history.append((self.n_evals, self.best_fitness))
        return fit

    def continuous(self, rng: np.random.Generator, lb: float = -6.0,
                   ub: float = 6.0) -> ContinuousObjective:
        return ContinuousObjective(self, rng, lb, ub)

    def to_result(self, wall_time_s: float) -> FSResult:
        if self.best_mask is None:
            raise RuntimeError("no evaluations performed")
        history = list(self.history)
        if not history or history[-1][0] != self.n_evals:
            history.append((self.n_evals, self.best_fitness))
        return FSResult(
            mask=self.best_mask.copy(),
            fitness=self.best_fitness,
            err=self.best_err,
            n_selected=int(self.best_mask.sum()),
            n_evals=self.n_evals,
            history=history,
            wall_time_s=wall_time_s,
            improvements=list(self.improvements),
        )
