import numpy as np
import pytest
from sklearn.datasets import make_classification

from phishfs.fs.evaluator import WrapperEvaluator
from phishfs.fs.framework import (
    BudgetExhausted,
    FSProblem,
    FSResult,
    binarize,
    fitness_value,
    s_transfer,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_fitness_value():
    assert fitness_value(0.1, 5, 50, 0.99) == pytest.approx(0.99 * 0.1 + 0.01 * 0.1)
    assert fitness_value(0.1, 5, 50, 0.99) == pytest.approx(0.1)


def test_s_transfer():
    assert s_transfer(np.array([0.0]))[0] == pytest.approx(0.5)
    out = s_transfer(np.array([-1000.0, 1000.0]))
    assert out[0] == pytest.approx(0.0) and out[1] == pytest.approx(1.0)


def test_binarize_never_empty(rng):
    assert binarize(np.full(10, -50.0), rng).sum() == 1


def test_binarize_extremes(rng):
    assert binarize(np.full(1000, 6.0), rng).mean() > 0.99


def test_cache_hits_count_toward_budget():
    calls = []
    p = FSProblem(lambda m: calls.append(1) or 0.2, 10, 0.99, budget=3)
    m = np.ones(10, bool)
    p.evaluate(m)
    p.evaluate(m)
    assert p.n_evals == 2 and len(calls) == 1


def test_budget_exhaustion_raises():
    p = FSProblem(lambda m: 0.2, 10, 0.99, budget=2)
    a, b, c = (np.zeros(10, bool) for _ in range(3))
    a[0] = b[1] = c[2] = True
    p.evaluate(a)
    p.evaluate(b)
    with pytest.raises(BudgetExhausted):
        p.evaluate(c)
    assert p.n_evals == 2


def test_invalid_masks():
    p = FSProblem(lambda m: 0.2, 10, 0.99, budget=5)
    with pytest.raises(ValueError):
        p.evaluate(np.zeros(10, bool))
    with pytest.raises(ValueError):
        p.evaluate(np.ones(9, bool))
    assert p.n_evals == 0


def test_best_tracking_and_result():
    errs = {0: 0.3, 1: 0.1, 2: 0.1}

    def err_fn(m):
        return errs[int(np.flatnonzero(m)[0])]

    p = FSProblem(err_fn, 10, 0.99, budget=10)
    for i in range(3):
        m = np.zeros(10, bool)
        m[i] = True
        p.evaluate(m)
    # mask 1 and 2 tie -> first (strictly lower required) stays
    assert p.best_mask.tolist() == [False, True] + [False] * 8
    assert p.best_err == pytest.approx(0.1)
    assert p.best_fitness == pytest.approx(0.99 * 0.1 + 0.01 * 0.1)
    r = p.to_result(1.5)
    assert isinstance(r, FSResult)
    assert r.n_selected == 1 and r.n_evals == 3 and r.wall_time_s == 1.5
    assert r.history[-1] == (3, p.best_fitness)


def test_history_monotone_and_progress(rng):
    d = 30
    p = FSProblem(lambda m: float(rng.random() * 0.5), d, 0.99, budget=100)
    assert p.progress == 0.0
    while True:
        m = rng.random(d) < 0.5
        m[0] = True
        try:
            p.evaluate(m)
        except BudgetExhausted:
            break
    assert p.progress == 1.0
    assert p.n_evals == 100
    best = [b for _, b in p.history]
    assert all(b2 <= b1 for b1, b2 in zip(best, best[1:]))
    assert [n for n, _ in p.history] == [20, 40, 60, 80, 100]
    r = p.to_result(0.0)
    assert r.history[-1][0] == 100
    assert len(r.history) == 5  # final point not duplicated


def test_to_result_appends_final_point():
    p = FSProblem(lambda m: 0.2, 10, 0.99, budget=100)
    m = np.zeros(10, bool)
    m[0] = True
    p.evaluate(m)
    assert p.history == []
    r = p.to_result(0.0)
    assert r.history == [(1, p.best_fitness)]


def test_continuous_objective(rng):
    seen = []
    p = FSProblem(lambda m: seen.append(m.copy()) or 0.2, 10, 0.99, budget=5)
    f = p.continuous(rng)
    assert f.dim == 10 and f.lb == -6.0 and f.ub == 6.0
    assert f.progress == 0.0
    f.tick()
    v = f(np.full(10, 100.0))  # clipped to 6 -> nearly all ones
    assert p.n_evals == 1 and f.progress == pytest.approx(0.2)
    assert v == pytest.approx(0.99 * 0.2 + 0.01 * seen[0].mean())
    assert seen[0].dtype == bool and seen[0].sum() >= 8


def test_wrapper_evaluator_learns():
    X, y = make_classification(
        n_samples=3000, n_features=20, n_informative=5, n_redundant=0,
        shuffle=False, random_state=0,
    )
    ev = WrapperEvaluator(X, y, seed=0)
    informative = np.zeros(20, bool)
    informative[:5] = True
    noise = np.zeros(20, bool)
    noise[10:15] = True
    assert ev(informative) < ev(noise)
    assert ev(informative) == ev(informative)  # deterministic


def test_wrapper_subsample_cap():
    X, y = make_classification(
        n_samples=30000, n_features=10, n_informative=4, weights=[0.7, 0.3],
        random_state=0,
    )
    ev = WrapperEvaluator(X, y, seed=1)
    assert len(ev.X_fit) + len(ev.X_val) == 10000
    assert len(ev.X_fit) == len(ev.y_fit) and len(ev.X_val) == len(ev.y_val)
    assert abs(ev.y_fit.mean() - y.mean()) < 0.01
    assert abs(ev.y_val.mean() - y.mean()) < 0.01


def test_wrapper_no_subsample_when_small():
    X, y = make_classification(n_samples=500, n_features=6, random_state=0)
    ev = WrapperEvaluator(X, y, seed=0)
    assert len(ev.X_fit) + len(ev.X_val) == 500


def test_improvements_exact():
    # err improves strictly at evaluations 1, 7 and 33; history_every=20 would only show 40
    d = 10
    errs = {n: 0.5 for n in range(1, 41)}
    errs.update({n: 0.4 for n in range(7, 41)})
    errs.update({n: 0.3 for n in range(33, 41)})
    calls = iter(range(1, 41))
    p = FSProblem(lambda m: errs[next(calls)], d, 1.0, budget=100, history_every=20)
    rng = np.random.default_rng(1)
    seen = set()
    while p.n_evals < 40:
        m = rng.random(d) < 0.5
        if not m.any() or m.tobytes() in seen:
            continue
        seen.add(m.tobytes())
        p.evaluate(m)
    assert [e for e, _ in p.improvements] == [1, 7, 33]
    assert [f for _, f in p.improvements] == [0.5, 0.4, 0.3]
    r = p.to_result(0.0)
    assert r.improvements == p.improvements
    assert r.improvements is not p.improvements
