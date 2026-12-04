"""HHO sanity check on benchmark functions (Heidari et al. 2019)."""
import numpy as np
import pytest

from phishfs.fs.framework import BudgetExhausted
from phishfs.fs.hho import optimize
from phishfs.sanity.benchmark_functions import FUNCTIONS, BenchmarkObjective


def _run(name, seed=0, dim=30, pop=30, iters=500):
    fn, lb, ub = FUNCTIONS[name]
    obj = BenchmarkObjective(fn, dim, lb, ub, iters)
    try:
        optimize(obj, np.random.default_rng(seed), pop)
    except BudgetExhausted:
        pass
    return obj


def test_known_optima():
    z = np.zeros(30)
    assert FUNCTIONS["F1"][0](z) == 0.0
    assert FUNCTIONS["F9"][0](z) == 0.0
    assert FUNCTIONS["F10"][0](z) == pytest.approx(0.0, abs=1e-12)
    assert FUNCTIONS["F11"][0](z) == pytest.approx(0.0, abs=1e-12)
    assert FUNCTIONS["F5"][0](np.ones(30)) == 0.0
    assert FUNCTIONS["F12"][0](-np.ones(30)) == pytest.approx(0.0, abs=1e-12)


def test_objective_budget_and_progress():
    fn, lb, ub = FUNCTIONS["F1"]
    obj = BenchmarkObjective(fn, 5, lb, ub, 4)
    ps = []
    with pytest.raises(BudgetExhausted):
        while True:
            obj.tick()
            ps.append(obj.progress)
    assert ps == [0.0, 0.25, 0.5, 0.75]
    assert obj(np.full(5, 1000.0)) == 5 * 100.0**2  # clipped to ub
    assert obj.best == 5 * 100.0**2


def test_sphere_reaches_near_zero():
    assert _run("F1").best < 1e-20


def test_rastrigin_reaches_near_zero():
    assert _run("F9").best < 1e-6
