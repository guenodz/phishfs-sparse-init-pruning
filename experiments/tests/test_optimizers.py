import numpy as np
import pytest

from phishfs.fs.framework import BudgetExhausted, FSProblem, binarize
from phishfs.fs.hho import EnergySchedule, LinearEnergy, levy
from phishfs.fs.registry import OPTIMIZERS, run_optimizer

D = 30


def _target() -> np.ndarray:
    t = np.random.default_rng(123).random(D) < 0.5
    if not t.any():
        t[0] = True
    return t


def planted(budget: int) -> FSProblem:
    target = _target()
    return FSProblem(
        err_fn=lambda m: float(np.count_nonzero(m != target)) / D,
        n_features=D, alpha=0.99, budget=budget)


def random_search_fitness(seed: int, budget: int) -> float:
    prob = planted(budget)
    rng = np.random.default_rng(seed)
    try:
        while True:
            m = rng.random(D) < 0.5
            if not m.any():
                m[rng.integers(D)] = True
            prob.evaluate(m)
    except BudgetExhausted:
        pass
    return prob.best_fitness


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_uses_exact_budget(name):
    res = run_optimizer(name, planted(300), np.random.default_rng(0), 20)
    assert res.n_evals == 300


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_valid_mask(name):
    res = run_optimizer(name, planted(300), np.random.default_rng(0), 20)
    assert res.mask.dtype == bool and res.mask.shape == (D,) and res.mask.any()
    assert res.wall_time_s >= 0


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_deterministic(name):
    def run():
        return run_optimizer(name, planted(300), np.random.default_rng(1), 20)
    a, b = run(), run()
    assert (a.mask == b.mask).all() and a.fitness == b.fitness


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_beats_random_search(name):
    seeds = tuple(range(10))  # 3 seeds was a coin flip for the weak HHO variants
    opt = np.mean([run_optimizer(name, planted(600), np.random.default_rng(s), 20).fitness
                   for s in seeds])
    rnd = np.mean([random_search_fitness(s, 600) for s in seeds])
    print(f"\n{name}: mean best fitness {opt:.5f} vs random search {rnd:.5f}")
    assert opt < rnd


def test_linear_energy():
    assert LinearEnergy().energy(0.5, 0.0) == 1.0
    assert LinearEnergy().energy(0.5, 1.0) == 0.0


def test_schedule_base_observe_is_noop_and_energy_abstract():
    s = EnergySchedule()
    assert s.observe(0.3) is None
    with pytest.raises(NotImplementedError):
        s.energy(0.1, 0.1)


def test_levy_shape_finite_and_deterministic():
    a = levy(50, np.random.default_rng(0))
    b = levy(50, np.random.default_rng(0))
    assert a.shape == (50,) and np.isfinite(a).all() and (a == b).all()


def test_schedule_observe_called_each_iteration():
    from phishfs.fs import hho

    class Spy(LinearEnergy):
        def __init__(self):
            self.seen = []

        def observe(self, best_fitness):
            self.seen.append(best_fitness)

    prob = planted(200)
    spy = Spy()
    with pytest.raises(BudgetExhausted):
        hho.optimize(prob.continuous(np.random.default_rng(0)),
                     np.random.default_rng(0), 10, schedule=spy)
    assert len(spy.seen) >= 2
    assert all(b <= a for a, b in zip(spy.seen, spy.seen[1:]))
