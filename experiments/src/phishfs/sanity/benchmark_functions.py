"""Benchmark functions (Heidari et al. 2019 / Yao et al. 1999) and a budgeted objective."""
from __future__ import annotations

from typing import Callable

import numpy as np

from phishfs.fs.framework import BudgetExhausted


def f1_sphere(x: np.ndarray) -> float:
    return float(np.sum(x ** 2))


def f5_rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def f9_rastrigin(x: np.ndarray) -> float:
    return float(np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0))


def f10_ackley(x: np.ndarray) -> float:
    n = x.size
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n) + 20.0 + np.e)


def f11_griewank(x: np.ndarray) -> float:
    i = np.arange(1, x.size + 1)
    return float(np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


def _u(x: np.ndarray, a: float, k: float, m: float) -> np.ndarray:
    return np.where(x > a, k * (x - a) ** m,
                    np.where(x < -a, k * (-x - a) ** m, 0.0))


def f12_penalized(x: np.ndarray) -> float:
    n = x.size
    y = 1.0 + (x + 1.0) / 4.0
    core = (10.0 * np.sin(np.pi * y[0]) ** 2
            + np.sum((y[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * y[1:]) ** 2))
            + (y[-1] - 1.0) ** 2)
    return float(np.pi / n * core + np.sum(_u(x, 10.0, 100.0, 4.0)))


# name -> (function, lower bound, upper bound)
FUNCTIONS: dict[str, tuple[Callable[[np.ndarray], float], float, float]] = {
    "F1": (f1_sphere, -100.0, 100.0),
    "F5": (f5_rosenbrock, -30.0, 30.0),
    "F9": (f9_rastrigin, -5.12, 5.12),
    "F10": (f10_ackley, -32.0, 32.0),
    "F11": (f11_griewank, -600.0, 600.0),
    "F12": (f12_penalized, -50.0, 50.0),
}


class BenchmarkObjective:
    """ContinuousObjective over a benchmark function with an iteration budget.

    ``tick()`` starts a new iteration and raises BudgetExhausted once ``iters``
    iterations have run; ``progress`` is the 0-based current iteration / iters.
    """

    def __init__(self, fn: Callable[[np.ndarray], float], dim: int,
                 lb: float, ub: float, iters: int):
        self.fn, self.dim, self.lb, self.ub, self.iters = fn, dim, lb, ub, iters
        self.t = -1
        self.best = float("inf")

    def tick(self) -> None:
        self.t += 1
        if self.t >= self.iters:
            raise BudgetExhausted(f"{self.iters} iterations spent")

    @property
    def progress(self) -> float:
        return self.t / self.iters

    def __call__(self, x: np.ndarray) -> float:
        val = self.fn(np.clip(x, self.lb, self.ub))
        if val < self.best:
            self.best = val
        return val
