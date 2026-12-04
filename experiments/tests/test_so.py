"""SO core (Hashim & Hussien 2022): benchmark sanity, paper constants, enhanced variants."""
import numpy as np
import pytest

from phishfs.fs import so
from phishfs.fs.agents import AgentPool
from phishfs.fs.framework import BudgetExhausted, FSProblem
from phishfs.fs.registry import ENHANCED, OPTIMIZERS, EnhanceCtx, run_enhanced
from phishfs.sanity.benchmark_functions import FUNCTIONS, BenchmarkObjective

D_FS = 30


def _bench(name, seed=0, dim=30, pop=30, iters=500):
    fn, lb, ub = FUNCTIONS[name]
    obj = BenchmarkObjective(fn, dim, lb, ub, iters)
    rng = np.random.default_rng(seed)
    try:
        so.optimize(AgentPool(obj, rng, pop, dim, lb, ub, "continuous"), rng)
    except BudgetExhausted:
        pass
    return obj


def _random_search_bench(name, n_evals, seed=0, dim=30):
    fn, lb, ub = FUNCTIONS[name]
    X = np.random.default_rng(seed).uniform(lb, ub, (n_evals, dim))
    return min(fn(x) for x in X)


def test_so_sphere():
    assert _bench("F1").best < 1e-8


def test_so_rastrigin_finite():
    obj = _bench("F9")
    # 30 initial + 30 per iteration for 500 iterations (upper bound on evaluations)
    rnd = _random_search_bench("F9", 30 + 30 * 500)
    assert np.isfinite(obj.best) and obj.best < rnd


def test_so_params_match_paper():
    assert so.THRESHOLD == 0.25
    assert so.THRESHOLD2 == 0.6
    assert so.C1 == 0.5
    assert so.C2 == 0.05
    assert so.C3 == 2.0
    assert so.FIGHT_RAND == 0.6
    assert so.P_EGG == 0.5


@pytest.mark.parametrize("n,expected", [(30, (15, 15)), (20, (10, 10)), (5, (3, 2)),
                                        (6, (3, 3))])
def test_so_group_split(n, expected):
    males, females = so.groups(n)
    assert (len(males), len(females)) == expected
    assert males.start == 0 and males.stop == females.start and females.stop == n


def test_so_schedules():
    # Eq. (4) Temp = exp(-t/T), Eq. (5) Q = C1 exp((t - T)/T) capped at 1, t/T = tau
    assert so.temperature(0.0) == 1.0
    assert so.temperature(0.5) == pytest.approx(np.exp(-0.5))
    assert so.food_quantity(1.0) == pytest.approx(0.5)
    assert so.food_quantity(0.0) == pytest.approx(0.5 * np.exp(-1))
    # phase boundaries: Q < 0.25 until tau = 1 + ln 0.5; Temp > 0.6 until tau = -ln 0.6
    t_q, t_temp = 1 + np.log(0.5), -np.log(0.6)
    assert so.phase(t_q - 1e-6, 0.0) == "explore"
    assert so.phase(t_q + 1e-6, 0.0) == "hot"
    assert so.phase(t_temp - 1e-6, 0.99) == "hot"
    assert so.phase(t_temp + 1e-6, 0.61) == "fight"
    assert so.phase(t_temp + 1e-6, 0.6) == "mate"


def test_so_hatch_uses_one_scalar_draw():
    # MATLAB lb + rand*(ub - lb): one scalar rand for the whole vector (Eqs. 19-20)
    x = so.hatch(-6.0, 6.0, 7, np.random.default_rng(0))
    assert x.shape == (7,) and np.all(x == x[0]) and -6.0 <= x[0] <= 6.0


def test_so_odd_population_runs():
    obj = _bench("F1", pop=5, iters=50)
    assert np.isfinite(obj.best)


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(123).random(D_FS) < 0.5
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D_FS,
                     n_features=D_FS, alpha=0.99, budget=budget)


def _scores():
    return np.random.default_rng(9).random(D_FS)


@pytest.mark.parametrize("mid", ["so_e@r0.10_s0.25", "so_e1", "so_e12@r0.25"])
def test_so_enhanced_variants_run(mid):
    from phishfs.methods import parse_method
    spec = parse_method(mid)
    ctx = EnhanceCtx(scores=_scores(), rho=spec.rho, s=spec.s)
    res = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert res.n_evals == 300
    assert res.mask.dtype == bool and res.mask.shape == (D_FS,) and res.mask.any()
    again = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_so_registry_entries():
    assert "so_plain" in OPTIMIZERS
    assert {"so_e", "so_e1", "so_e12"} <= set(ENHANCED)


def test_so_greedy_pool_never_worsens():
    """The code replaces a snake only by a strictly better candidate (including the
    egg-hatch replacement of the worst snakes): per-agent fitness is non-increasing."""
    prob = planted(1500)
    rng = np.random.default_rng(3)
    pool = AgentPool(prob, rng, 20, D_FS, -6.0, 6.0, "plain")
    seen = [pool.fit.copy()]
    orig = pool.end_iteration

    def spy(it):
        orig(it)
        seen.append(pool.fit.copy())
    pool.end_iteration = spy
    with pytest.raises(BudgetExhausted):
        so.optimize(pool, rng)
    assert len(seen) > 30   # reaches the exploitation phases (tau > 0.31)
    for a, b in zip(seen, seen[1:]):
        assert (b <= a).all()


def test_so_food_is_best_of_group_bests():
    """Xfood is the better group best; with greedy updates it is the pool's best."""
    fn, lb, ub = FUNCTIONS["F1"]
    obj = BenchmarkObjective(fn, 10, lb, ub, 40)
    rng = np.random.default_rng(1)
    pool = AgentPool(obj, rng, 10, 10, lb, ub, "continuous")
    foods = []
    orig = so._food

    def spy(*a):
        out = orig(*a)
        foods.append((out[1], float(pool.best()[1])))
        return out
    so._food = spy
    try:
        with pytest.raises(BudgetExhausted):
            so.optimize(pool, rng)
    finally:
        so._food = orig
    assert len(foods) > 10
    assert all(f == b for f, b in foods)


def test_sanity_runner_supports_so():
    from phishfs.sanity.run_sanity import CORES, run_one
    assert "so" in CORES
    assert np.isfinite(run_one("F1", 5, 6, 10, 0, "so"))
