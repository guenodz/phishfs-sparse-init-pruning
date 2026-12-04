import numpy as np
import pytest

from phishfs.fs.agents import AgentPool
from phishfs.fs.enhance import Pruner, v_flip
from phishfs.fs.framework import BudgetExhausted, FSProblem, binarize
from phishfs.sanity.benchmark_functions import BenchmarkObjective, f1_sphere

D = 12


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(5).random(D) < 0.5
    target[0] = True
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D,
                     n_features=D, alpha=0.99, budget=budget)


def make(mode="e1", budget=200, pop=5, seed=0, **kw):
    prob = planted(budget)
    pool = AgentPool(prob, np.random.default_rng(seed), pop, D, -6.0, 6.0, mode, **kw)
    return prob, pool


def test_pool_plain_matches_phase1_binarization():
    prob, pool = make("plain", pop=3, seed=7)
    # replay the constructor's rng stream: positions, then per-agent binarize
    rng = np.random.default_rng(7)
    X0 = rng.uniform(-6.0, 6.0, (3, D))
    for i in range(3):
        assert np.array_equal(pool.masks[i], binarize(np.clip(X0[i], -6, 6), rng))
    assert np.array_equal(pool.X, X0)
    # a candidate move: mask equals binarize(clip(x)) from the same stream state
    state = pool.rng.bit_generator.state
    x_new = np.random.default_rng(1).uniform(-9, 9, D)
    pool.move(1, x_new)
    r2 = np.random.default_rng()
    r2.bit_generator.state = state
    assert np.array_equal(pool.masks[1], binarize(np.clip(x_new, -6, 6), r2))
    assert np.array_equal(pool.X[1], np.clip(x_new, -6, 6))
    assert pool.fit[1] == prob.evaluate(pool.masks[1])


def test_pool_constructor_evaluates_in_order_and_counts():
    prob, pool = make("e1", pop=5)
    assert prob.n_evals == 5
    assert pool.fit.shape == (5,) and np.isfinite(pool.fit).all()
    assert pool.progress == prob.progress == 5 / 200


def test_pool_e1_init_masks_used_and_copied():
    init = np.random.default_rng(2).random((5, D)) < 0.4
    init[:, 0] = True
    keep = init.copy()
    _, pool = make("e1", init_masks=init)
    assert np.array_equal(pool.masks, keep)
    init[:] = False
    assert np.array_equal(pool.masks, keep)


def test_pool_e1_default_init_masks_valid():
    _, pool = make("e1", pop=8)
    assert pool.masks.dtype == bool and pool.masks.any(axis=1).all()


def test_pool_e1_unmoved_keeps_mask_and_fitness():
    prob, pool = make("e1")
    n0, m0, f0 = prob.n_evals, pool.masks[2].copy(), pool.fit[2]
    # unchanged after clipping: x already inside bounds, same position
    assert pool.try_move(2, pool.X[2].copy()) == f0
    pool.accept(2)
    assert prob.n_evals == n0
    assert np.array_equal(pool.masks[2], m0) and pool.fit[2] == f0
    assert pool.move(2, pool.X[2].copy()) == f0
    assert prob.n_evals == n0


def test_pool_unmoved_after_clip_spends_nothing():
    prob, pool = make("plain")
    pool.move(0, np.full(D, 50.0))
    n = prob.n_evals
    pool.move(0, np.full(D, 99.0))  # clips to the same all-ub vector
    assert prob.n_evals == n


def test_pool_e1_candidate_uses_v_flip_of_own_mask():
    prob, pool = make("e1", seed=3)
    state = pool.rng.bit_generator.state
    x_new = pool.X[1] + np.random.default_rng(4).normal(size=D)
    x_new = np.clip(x_new, -6, 6)
    dx = x_new - pool.X[1]
    r2 = np.random.default_rng()
    r2.bit_generator.state = state
    expect = v_flip(pool.masks[1], dx, r2)
    f = pool.try_move(1, x_new)
    pool.accept(1)
    assert np.array_equal(pool.masks[1], expect)
    assert f == pool.fit[1]


def test_pool_reject_restores_position_and_mask():
    prob, pool = make("e1")
    X0, M0, F0 = pool.X.copy(), pool.masks.copy(), pool.fit.copy()
    n = prob.n_evals
    pool.try_move(3, pool.X[3] + 2.0)
    assert prob.n_evals == n + 1
    pool.reject(3)
    assert np.array_equal(pool.X, X0) and np.array_equal(pool.masks, M0)
    assert np.array_equal(pool.fit, F0)


def test_pool_accept_commits_and_pending_overwrites():
    prob, pool = make("plain")
    pool.try_move(0, np.full(D, 1.0))
    x2 = np.full(D, -1.0)
    f2 = pool.try_move(0, x2)  # overwrites the first pending
    pool.accept(0)
    assert np.array_equal(pool.X[0], x2) and pool.fit[0] == f2
    with pytest.raises(RuntimeError):
        pool.accept(0)
    with pytest.raises(RuntimeError):
        pool.reject(0)


def test_pool_accept_reject_without_pending_raises():
    _, pool = make("e1")
    with pytest.raises(RuntimeError):
        pool.accept(1)
    with pytest.raises(RuntimeError):
        pool.reject(1)


def test_pool_views_are_read_only():
    _, pool = make("e1")
    for arr in (pool.X, pool.fit, pool.masks):
        with pytest.raises(ValueError):
            arr[0] = arr[0]
    # views track later commits
    before = pool.X[0].copy()
    pool.move(0, before + 1.0)
    assert not np.array_equal(pool.X[0], before)


def test_pool_best_ties_lowest_index():
    _, pool = make("e1", pop=4)
    pool._fit[:] = [3.0, 1.0, 1.0, 2.0]
    assert pool.best() == (1, 1.0)


class StubPruner:
    def __init__(self):
        self.calls = []

    def maybe_prune(self, mask, fitness, improved, iteration):
        self.calls.append((mask.copy(), fitness, improved, iteration))
        new = mask.copy()
        new[np.flatnonzero(new)[-1]] = False
        return (new, fitness - 0.1) if new.any() else (mask, fitness)


def test_pool_end_iteration_prunes_best():
    prob, pool = make("e1", pop=4)
    stub = StubPruner()
    pool.pruner = stub
    idx, f = pool.best()
    m = pool.masks[idx].copy()
    X0 = pool.X.copy()
    pool.end_iteration(0)
    assert len(stub.calls) == 1
    assert stub.calls[0][2] is True and stub.calls[0][3] == 0
    assert np.array_equal(stub.calls[0][0], m)
    if m.sum() > 1:
        assert pool.masks[idx].sum() == m.sum() - 1
        assert pool.fit[idx] == pytest.approx(f - 0.1)
    assert np.array_equal(pool.X, X0)


def test_pool_end_iteration_improved_flag_and_worse_result_ignored():
    _, pool = make("e1", pop=4)

    class Worse:
        calls = []

        def maybe_prune(self, mask, fitness, improved, iteration):
            self.calls.append(improved)
            return np.ones_like(mask), fitness + 1.0

    w = Worse()
    pool.pruner = w
    m0, f0 = pool.masks.copy(), pool.fit.copy()
    pool.end_iteration(0)
    pool.end_iteration(1)  # best did not strictly improve
    assert w.calls == [True, False]
    assert np.array_equal(pool.masks, m0) and np.array_equal(pool.fit, f0)
    # strictly better best -> improved again
    i, _ = pool.best()
    pool._fit[i] -= 0.5
    pool.end_iteration(2)
    assert w.calls == [True, False, True]


def test_pool_end_iteration_without_pruner_is_noop():
    _, pool = make("e1")
    M, F = pool.masks.copy(), pool.fit.copy()
    pool.end_iteration(0)
    assert np.array_equal(pool.masks, M) and np.array_equal(pool.fit, F)


def test_pool_continuous_mode_benchmark():
    obj = BenchmarkObjective(f1_sphere, 5, -100.0, 100.0, 10)
    pool = AgentPool(obj, np.random.default_rng(0), 4, 5, -100.0, 100.0, "continuous")
    assert pool.masks is None
    assert pool.move(0, np.zeros(5)) == 0.0
    assert pool.best() == (0, 0.0)
    assert pool.progress == obj.progress == -0.1
    pool.tick()
    assert obj.t == 0


def test_pool_mode_objective_validation():
    obj = BenchmarkObjective(f1_sphere, 5, -100.0, 100.0, 10)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        AgentPool(obj, rng, 4, 5, -1.0, 1.0, "plain")
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D, -1.0, 1.0, "continuous")
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D, -1.0, 1.0, "bogus")
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D + 1, -1.0, 1.0, "e1")
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D, -1.0, 1.0, "plain",
                  init_masks=np.ones((4, D), dtype=bool))
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D, -1.0, 1.0, "e1",
                  init_masks=np.ones((3, D), dtype=bool))
    with pytest.raises(ValueError):
        AgentPool(obj, rng, 4, 5, -1.0, 1.0, "continuous", pruner=StubPruner())


def test_pool_constructor_budget_exhausted_propagates():
    with pytest.raises(BudgetExhausted):
        make("e1", budget=3, pop=5)


def test_pool_budget_exhausted_mid_prune():
    prob = planted(25)
    scores = np.random.default_rng(0).random(D)
    pruner = Pruner(prob, scores, share=1.0)
    rng = np.random.default_rng(0)
    init = np.ones((20, D), dtype=bool)
    pool = AgentPool(prob, rng, 20, D, -6.0, 6.0, "e1", init_masks=init, pruner=pruner)
    assert prob.n_evals == 20
    before_m, before_f = pool.masks.copy(), pool.fit.copy()
    with pytest.raises(BudgetExhausted):
        pool.end_iteration(0)
    assert prob.n_evals == 25
    assert prob.best_mask is not None and prob.best_mask.any()
    assert prob.best_mask.dtype == bool and prob.best_mask.shape == (D,)
    # a pool left mid-prune is untouched
    assert np.array_equal(pool.masks, before_m) and np.array_equal(pool.fit, before_f)


# -- Amendment A: init_positions and the E3' write-back (plain mode) --------------

def test_pool_init_positions_plain_only_and_shape_checked():
    rng = np.random.default_rng(0)
    obj = BenchmarkObjective(f1_sphere, 5, -100.0, 100.0, 10)
    with pytest.raises(ValueError):
        AgentPool(planted(50), rng, 4, D, -6.0, 6.0, "e1", init_positions=np.zeros(D))
    with pytest.raises(ValueError):
        AgentPool(obj, rng, 4, 5, -100.0, 100.0, "continuous", init_positions=np.zeros(5))
    for bad in (np.zeros(D + 1), np.zeros((3, D)), np.zeros((4, D, 1))):
        with pytest.raises(ValueError):
            AgentPool(planted(50), rng, 4, D, -6.0, 6.0, "plain", init_positions=bad)


def test_pool_init_positions_broadcast_clipped_and_binarized():
    x0 = np.linspace(-9.0, 9.0, D)
    keep = x0.copy()
    _, pool = make("plain", pop=4, seed=11, init_positions=x0)
    x0[:] = 0.0                                   # the pool holds its own copy
    expect = np.clip(keep, -6.0, 6.0)
    assert np.array_equal(pool.X, np.tile(expect, (4, 1)))
    # no uniform draw: the rng stream goes straight to the per-agent binarization
    rng = np.random.default_rng(11)
    for i in range(4):
        assert np.array_equal(pool.masks[i], binarize(expect, rng))
    full = np.random.default_rng(1).uniform(-8, 8, (4, D))
    _, pool = make("plain", pop=4, init_positions=full)
    assert np.array_equal(pool.X, np.clip(full, -6.0, 6.0))


def test_pool_plain_prune_writes_back_positions():
    _, pool = make("plain", pop=4, seed=2)
    stub = StubPruner()
    pool.pruner = stub
    idx, f = pool.best()
    m, x = pool.masks[idx].copy(), pool.X[idx].copy()
    X_other = np.delete(pool.X.copy(), idx, axis=0)
    assert m.sum() > 1
    ev = pool.end_iteration(0)
    removed = m & ~pool.masks[idx]
    assert removed.sum() == 1
    assert (pool.X[idx][removed] == -6.0).all()
    assert np.array_equal(pool.X[idx][~removed], x[~removed])
    assert pool.fit[idx] == pytest.approx(f - 0.1)
    assert np.array_equal(np.delete(pool.X, idx, axis=0), X_other)
    assert ev.idx == idx
    assert np.array_equal(ev.old_x, x) and np.array_equal(ev.new_x, pool.X[idx])
    assert ev.new_f == pool.fit[idx]


def test_pool_end_iteration_returns_none_without_accepted_prune():
    _, pool = make("plain", pop=4)
    assert pool.end_iteration(0) is None            # no pruner
    pool.pruner = type("W", (), {"maybe_prune":
                                 lambda self, m, f, imp, it: (np.ones_like(m), f + 1.0)})()
    X0 = pool.X.copy()
    assert pool.end_iteration(1) is None            # worse result rejected
    assert np.array_equal(pool.X, X0)
    _, pool = make("e1", pop=4)                     # e1: positions never change
    pool.pruner = StubPruner()
    X0 = pool.X.copy()
    assert pool.end_iteration(0) is None
    assert np.array_equal(pool.X, X0)
