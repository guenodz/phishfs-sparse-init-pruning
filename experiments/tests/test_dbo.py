"""DBO core (Xue & Shen 2022): benchmark sanity, paper constants, enhanced variants."""
import numpy as np
import pytest

from phishfs.fs import dbo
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
        dbo.optimize(AgentPool(obj, rng, pop, dim, lb, ub, "continuous"), rng)
    except BudgetExhausted:
        pass
    return obj


def _random_search_bench(name, n_evals, seed=0, dim=30):
    fn, lb, ub = FUNCTIONS[name]
    X = np.random.default_rng(seed).uniform(lb, ub, (n_evals, dim))
    return min(fn(x) for x in X)


def test_dbo_sphere():
    assert _bench("F1").best < 1e-8


def test_dbo_rastrigin_finite():
    obj = _bench("F9")
    # 30 initial + 30 per iteration for 500 iterations (upper bound on evaluations)
    rnd = _random_search_bench("F9", 30 + 30 * 500)
    assert np.isfinite(obj.best) and obj.best < rnd


def test_dbo_params_match_paper():
    assert dbo.K == 0.1
    assert dbo.B == 0.3
    assert dbo.S == 0.5
    assert dbo.LAMBDA == 0.1
    assert dbo.P_ROLL_NO_OBSTACLE == 0.9
    assert dbo.ROLE_COUNTS_N30 == (6, 6, 7, 11)


@pytest.mark.parametrize("n,expected", [(30, (6, 6, 7, 11)), (20, (4, 4, 5, 7)),
                                        (10, (2, 2, 2, 4))])
def test_dbo_role_split(n, expected):
    sizes = tuple(len(r) for r in dbo.role_ranges(n))
    assert sizes == expected and sum(sizes) == n
    # contiguous, in paper order: rolling, brood, small, thief
    assert dbo.role_ranges(n)[0].start == 0 and dbo.role_ranges(n)[-1].stop == n


def test_dbo_bounds_lower_then_upper():
    # MATLAB Bounds(): lower bound first, then upper; Ub wins where Lb > Ub
    x = np.array([-5.0, 0.0, 5.0, 2.0])
    lo = np.array([-1.0, -1.0, -1.0, 3.0])
    hi = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.array_equal(dbo.bounds(x, lo, hi), [-1.0, 0.0, 1.0, 1.0])


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(123).random(D_FS) < 0.5
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D_FS,
                     n_features=D_FS, alpha=0.99, budget=budget)


def _ctx():
    scores = np.random.default_rng(9).random(D_FS)
    return EnhanceCtx(scores=scores, rho=None, s=None)


@pytest.mark.parametrize("mid", ["dbo_e@r0.10_s0.25", "dbo_e1", "dbo_e12@r0.25"])
def test_dbo_enhanced_variants_run(mid):
    from phishfs.methods import parse_method
    spec = parse_method(mid)
    ctx = EnhanceCtx(scores=_ctx().scores, rho=spec.rho, s=spec.s)
    res = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert res.n_evals == 300
    assert res.mask.dtype == bool and res.mask.shape == (D_FS,) and res.mask.any()
    again = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, ctx)
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_registry_entries():
    assert "dbo_plain" in OPTIMIZERS
    assert {"dbo_e", "dbo_e1", "dbo_e12"} <= set(ENHANCED)


def test_run_enhanced_rejects_mismatched_ctx_and_unknown():
    ctx = EnhanceCtx(scores=_ctx().scores, rho=0.25, s=None)
    with pytest.raises(ValueError):
        run_enhanced("dbo_e12@r0.10", planted(100), np.random.default_rng(0), 20, ctx)
    with pytest.raises(ValueError):
        run_enhanced("dbo_plain", planted(100), np.random.default_rng(0), 20,
                     EnhanceCtx(scores=_ctx().scores, rho=None, s=None))


def test_dbo_e12_uses_sparse_init_and_e_prunes():
    """_e12 starts from E2 masks (sparser than plain init); _e spends pruning evals."""
    from phishfs.fs import registry
    scores = _ctx().scores
    pool = registry._enhanced_pool("e12", planted(300), np.random.default_rng(0), 20,
                                   EnhanceCtx(scores, 0.10, None))
    assert pool.mode == "e1" and pool.pruner is None
    assert pool.masks.sum(axis=1).mean() < 0.3 * D_FS
    pool = registry._enhanced_pool("e", planted(300), np.random.default_rng(0), 20,
                                   EnhanceCtx(scores, 0.10, 0.25))
    assert pool.mode == "e1" and pool.pruner is not None and pool.pruner.share == 0.25
    pool = registry._enhanced_pool("e1", planted(300), np.random.default_rng(0), 20,
                                   EnhanceCtx(scores, None, None))
    assert pool.mode == "e1" and pool.pruner is None


def test_dbo_greedy_pool_never_worsens():
    """The pool holds personal bests: per-agent fitness is non-increasing."""
    prob = planted(400)
    rng = np.random.default_rng(3)
    pool = AgentPool(prob, rng, 20, D_FS, -6.0, 6.0, "plain")
    seen = [pool.fit.copy()]
    orig = pool.end_iteration

    def spy(it):
        orig(it)
        seen.append(pool.fit.copy())
    pool.end_iteration = spy
    with pytest.raises(BudgetExhausted):
        dbo.optimize(pool, rng)
    assert len(seen) > 3
    for a, b in zip(seen, seen[1:]):
        assert (b <= a).all()


def test_sanity_runner_supports_dbo():
    from phishfs.sanity.run_sanity import CORES, run_one
    assert "dbo" in CORES
    assert np.isfinite(run_one("F1", 5, 6, 10, 0, "dbo"))
