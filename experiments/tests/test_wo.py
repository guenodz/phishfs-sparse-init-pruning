"""WO core (Han et al. 2024): benchmark sanity, source constants, enhanced variants."""
import math

import numpy as np
import pytest

from phishfs.fs import wo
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
        wo.optimize(AgentPool(obj, rng, pop, dim, lb, ub, "continuous"), rng)
    except BudgetExhausted:
        pass
    return obj


def _random_search_bench(name, n_evals, seed=0, dim=30):
    fn, lb, ub = FUNCTIONS[name]
    X = np.random.default_rng(seed).uniform(lb, ub, (n_evals, dim))
    return min(fn(x) for x in X)


def test_wo_sphere():
    assert _bench("F1").best < 1e-8


def test_wo_rastrigin_finite():
    obj = _bench("F9")
    # 30 initial + 30 per iteration for 500 iterations (upper bound on evaluations)
    rnd = _random_search_bench("F9", 30 + 30 * 500)
    assert np.isfinite(obj.best) and obj.best < rnd


def test_wo_params_match_paper():
    assert wo.P_FEMALE == 0.4
    assert wo.HALTON_BASE == 7
    assert wo.LEVY_BETA == 1.5
    assert wo.DANGER_MIGRATE == 1.0
    assert wo.SAFETY_ROOST == 0.5
    assert wo.DANGER_FLEE == 0.5
    assert wo.BETA_SLOPE == 10.0


@pytest.mark.parametrize("n,expected", [(20, (8, 8, 4)), (30, (12, 12, 6)),
                                        (5, (2, 2, 1)), (10, (4, 4, 2))])
def test_wo_group_split(n, expected):
    males, females, juveniles = wo.groups(n)
    assert (len(males), len(females), len(juveniles)) == expected
    assert males.start == 0 and males.stop == females.start
    assert females.stop == juveniles.start and juveniles.stop == n


def test_wo_halton_radical_inverse_base7():
    assert wo.halton(1, 7) == pytest.approx(1 / 7)
    assert wo.halton(6, 7) == pytest.approx(6 / 7)
    assert wo.halton(7, 7) == pytest.approx(1 / 49)
    assert wo.halton(8, 7) == pytest.approx(1 / 7 + 1 / 49)
    assert wo.halton(0, 7) == 0.0


def test_wo_schedules():
    # alpha = 1 - t/T, beta = 1 - 1/(1 + exp((T/2 - t)/T * 10)), t/T = tau
    assert wo.alpha(0.0) == 1.0 and wo.alpha(0.25) == 0.75
    assert wo.beta(0.5) == pytest.approx(0.5)
    assert wo.beta(0.0) == pytest.approx(1 - 1 / (1 + math.exp(5)))
    assert wo.beta(1.0) == pytest.approx(1 - 1 / (1 + math.exp(-5)))


def test_wo_phase():
    assert wo.phase(1.0, 0.9) == "migrate" and wo.phase(-1.2, 0.1) == "migrate"
    assert wo.phase(0.99, 0.5) == "roost" and wo.phase(-0.2, 0.7) == "roost"
    assert wo.phase(0.5, 0.49) == "flee" and wo.phase(-0.7, 0.1) == "flee"
    assert wo.phase(0.49, 0.49) == "gather" and wo.phase(0.0, 0.0) == "gather"


def test_wo_levy_scale():
    # Mantegna sigma for beta = 1.5 (the code has no 0.05 factor)
    assert wo.levy_sigma() == pytest.approx(0.696574502, rel=1e-6)
    a = wo.levy(5, np.random.default_rng(0))
    b = wo.levy(5, np.random.default_rng(0))
    assert a.shape == (5,) and (a == b).all()


def test_wo_memory_rules():
    # Best strictly better; Second only if strictly between Best and Second
    # (an improved Best does not demote the old Best to Second).
    mem = wo.Memory(3)
    mem.update(np.array([[1.0] * 3, [2.0] * 3, [3.0] * 3]), np.array([5.0, 3.0, 4.0]))
    assert mem.best_f == 3.0 and (mem.best_x == 2.0).all()
    assert mem.second_f == 4.0 and (mem.second_x == 3.0).all()
    mem.update(np.array([[7.0] * 3]), np.array([1.0]))
    assert mem.best_f == 1.0 and mem.second_f == 4.0
    mem.update(np.array([[8.0] * 3, [9.0] * 3]), np.array([1.0, 3.5]))
    assert mem.best_f == 1.0 and (mem.best_x == 7.0).all()
    assert mem.second_f == 3.5 and (mem.second_x == 9.0).all()


def test_wo_roost_rules():
    """Males -> Halton points (one scalar per male, all coordinates equal); female k
    moves toward male k's new position and the leader; juveniles follow Eqs. (13)-(15)."""
    n, D, lb, ub = 10, 4, -6.0, 6.0
    rng = np.random.default_rng(5)
    X = rng.uniform(lb, ub, (n, D))
    best = rng.uniform(lb, ub, D)
    a = 0.3
    new = wo.roost(X, best, a, lb, ub, np.random.default_rng(1))
    males, females, juveniles = wo.groups(n)
    for k, i in enumerate(males):
        assert np.allclose(new[i], lb + wo.halton(k + 1, 7) * (ub - lb))
    for k, j in enumerate(females):
        exp = X[j] + a * (new[males[k]] - X[j]) + (1 - a) * (best - X[j])
        assert np.allclose(new[j], exp)
    r = np.random.default_rng(1)
    for i in juveniles:
        p = r.random()
        o = best + X[i] * wo.levy(D, r)
        assert np.allclose(new[i], p * (o - X[i]))


def test_wo_odd_population_runs():
    obj = _bench("F1", pop=5, iters=50)
    assert np.isfinite(obj.best)


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(123).random(D_FS) < 0.5
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D_FS,
                     n_features=D_FS, alpha=0.99, budget=budget)


def _scores():
    return np.random.default_rng(9).random(D_FS)


@pytest.mark.parametrize("mid", ["wo_e@r0.10_s0.25", "wo_e1", "wo_e12@r0.25"])
def test_wo_enhanced_variants_run(mid):
    from phishfs.methods import parse_method
    spec = parse_method(mid)
    ctx = EnhanceCtx(scores=_scores(), rho=spec.rho, s=spec.s)
    res = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert res.n_evals == 300
    assert res.mask.dtype == bool and res.mask.shape == (D_FS,) and res.mask.any()
    again = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_wo_registry_entries():
    assert "wo_plain" in OPTIMIZERS
    assert {"wo_e", "wo_e1", "wo_e12"} <= set(ENHANCED)
    assert {"wo_e2", "wo_e23"} <= set(ENHANCED)  # Amendment A


def test_wo_moves_are_unconditional():
    """WO has no greedy selection: positions are replaced every iteration, so some
    agent's fitness gets worse between iterations, while the core-side best only
    improves."""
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
        wo.optimize(pool, rng)
    assert any((b > a).any() for a, b in zip(seen, seen[1:]))
    assert prob.to_result(0.0).fitness <= min(f.min() for f in seen)


def test_sanity_runner_supports_wo():
    from phishfs.sanity.run_sanity import CORES, run_one
    assert "wo" in CORES
    assert np.isfinite(run_one("F1", 5, 6, 10, 0, "wo"))
