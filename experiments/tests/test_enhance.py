import numpy as np
import pytest

from phishfs.fs.enhance import Pruner, inclusion_probs, mi_scores, sparse_init_masks, v_flip
from phishfs.fs.framework import FSProblem


def test_mi_scores_shape_and_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    X = rng.normal(size=(300, 4))
    X[:, 2] += 3.0 * y
    s = mi_scores(X, y, 0)
    assert s.shape == (4,)
    assert int(np.argmax(s)) == 2
    assert np.array_equal(s, mi_scores(X, y, 0))


def test_v_flip_zero_dx_keeps_mask():
    rng = np.random.default_rng(0)
    mask = rng.random(40) < 0.5
    out = v_flip(mask, np.zeros(40), np.random.default_rng(1))
    assert np.array_equal(out, mask)
    assert out is not mask


def test_v_flip_rate():
    D = 20000
    mask = np.zeros(D, dtype=bool)
    mask[::2] = True
    out = v_flip(mask, np.full(D, 0.5), np.random.default_rng(3))
    frac = float(np.mean(out != mask))
    assert abs(frac - np.tanh(0.5)) < 0.01


def test_v_flip_repairs_empty_and_does_not_mutate():
    mask = np.array([True, False, False, False])
    before = mask.copy()
    # large negative/positive dx flips (almost) surely: bit 0 flips off, others stay
    dx = np.array([50.0, 0.0, 0.0, 0.0])
    out = v_flip(mask, dx, np.random.default_rng(0))
    assert out.any()
    assert np.array_equal(mask, before)


def test_sparse_init_expected_size():
    D = 50
    scores = np.random.default_rng(0).random(D)
    masks = sparse_init_masks(scores, 0.25, 4000, np.random.default_rng(1))
    assert masks.shape == (4000, D) and masks.dtype == bool
    assert abs(masks.sum(axis=1).mean() - 12.5) < 0.3
    cm = masks.mean(axis=0)
    assert cm[int(np.argmax(scores))] > cm[int(np.argmin(scores))]


def test_sparse_init_small_D():
    masks = sparse_init_masks(np.arange(9, dtype=float), 0.10, 500, np.random.default_rng(0))
    assert masks.shape == (500, 9)
    assert masks.any(axis=1).all()


@pytest.mark.parametrize("D,rho", [(50, 0.25), (50, 0.10), (9, 0.10), (200, 0.25), (10, 0.9)])
def test_sparse_init_bisection_after_clip(D, rho):
    scores = np.random.default_rng(D).random(D)
    p = inclusion_probs(scores, rho)
    assert p.min() >= 0.01 - 1e-12 and p.max() <= 0.95 + 1e-12
    target = min(max(rho * D, 0.01 * D), 0.95 * D)
    assert abs(p.sum() - target) < 1e-6
    # monotone in MI
    order = np.argsort(-scores, kind="stable")
    assert np.all(np.diff(p[order]) <= 1e-12)


def test_inclusion_probs_clipping_binds():
    # D=1000, rho=0.5: linear weights overshoot 0.95 at the top and undershoot 0.01 at the bottom
    p = inclusion_probs(np.arange(1000, dtype=float)[::-1], 0.5)
    assert (p == 0.95).any() and (p == 0.01).any()
    assert abs(p.sum() - 500.0) < 1e-6


def test_inclusion_probs_stable_ties():
    p = inclusion_probs(np.zeros(6), 0.5)
    assert np.all(np.diff(p) <= 1e-12)  # ties ranked by index, rank 1 = index 0


class Recorder:
    def __init__(self, fn=None):
        self.calls = []
        self.fn = fn or (lambda m: 0.1)

    def __call__(self, mask):
        self.calls.append(mask.copy())
        return self.fn(mask)


def make_problem(D=12, budget=1000, fn=None):
    rec = Recorder(fn)
    return FSProblem(rec, D, 0.99, budget), rec


def test_pruner_removal_order_and_acceptance():
    D = 12
    problem, rec = make_problem(D)
    scores = np.arange(D, dtype=float)[::-1].copy()  # feature 11 has lowest MI
    pr = Pruner(problem, scores, share=1.0)
    mask = np.ones(D, dtype=bool)
    fit = problem.evaluate(mask)
    rec.calls.clear()
    before = mask.copy()
    new_mask, new_fit = pr.maybe_prune(mask, fit, True, 0)
    assert np.array_equal(mask, before)  # no in-place mutation
    assert pr.used == 10 and len(rec.calls) == 10
    # removals tried in ascending MI order: 11, 10, ..., 2, each accepted
    expect = np.ones(D, dtype=bool)
    for k, j in enumerate(range(11, 1, -1)):
        expect[j] = False
        assert np.array_equal(rec.calls[k], expect)
    assert np.array_equal(new_mask, expect)
    assert new_fit < fit


def test_pruner_rejects_worse():
    D = 6
    scores = np.arange(D, dtype=float)[::-1].copy()  # removal order 5,4,3,2,1,0

    def fn(m):
        return 0.5 if not m[4] else 0.1  # removing feature 4 hurts a lot

    problem, rec = make_problem(D, fn=fn)
    pr = Pruner(problem, scores, share=1.0)
    mask = np.ones(D, dtype=bool)
    fit = problem.evaluate(mask)
    new_mask, new_fit = pr.maybe_prune(mask, fit, True, 0)
    assert new_mask[4]
    assert not new_mask[5]
    assert new_fit == pytest.approx(
        problem.evaluate(new_mask))  # consistent with problem accounting


def test_pruner_never_empties_mask():
    problem, rec = make_problem(5)
    pr = Pruner(problem, np.arange(5.0), share=1.0)
    mask = np.zeros(5, dtype=bool)
    mask[2] = True
    fit = problem.evaluate(mask)
    n0 = problem.n_evals
    out, f = pr.maybe_prune(mask, fit, True, 0)
    assert pr.used == 0 and problem.n_evals == n0
    assert np.array_equal(out, mask) and f == fit

    # shrinks down to exactly one feature, never zero
    problem, rec = make_problem(4)
    pr = Pruner(problem, np.arange(4.0), share=1.0, per_call=10)
    mask = np.ones(4, dtype=bool)
    fit = problem.evaluate(mask)
    out, _ = pr.maybe_prune(mask, fit, True, 0)
    assert out.sum() == 1


def test_pruner_share_cap():
    problem, rec = make_problem(D=60, budget=100)
    pr = Pruner(problem, np.arange(60.0), share=0.10, every=1, per_call=10)
    mask = np.ones(60, dtype=bool)
    fit = problem.evaluate(mask)
    for it in range(20):
        mask, fit = pr.maybe_prune(mask, fit, True, it)
    assert pr.used == 10
    assert problem.n_evals == 1 + 10


def test_pruner_trigger_rules():
    problem, rec = make_problem(D=40, budget=1000)
    pr = Pruner(problem, np.arange(40.0), share=1.0, every=5, per_call=2, late_tau=0.95)
    mask = np.ones(40, dtype=bool)
    fit = problem.evaluate(mask)
    # not improved: nothing
    m, f = pr.maybe_prune(mask, fit, False, 0)
    assert pr.used == 0 and np.array_equal(m, mask) and f == fit
    # improved at iteration 0: call
    m, f = pr.maybe_prune(mask, fit, True, 0)
    assert pr.used == 2
    # improved again within 5 iterations: suppressed
    for it in (1, 2, 3, 4):
        pr.maybe_prune(m, f, True, it)
    assert pr.used == 2
    pr.maybe_prune(m, f, True, 5)
    assert pr.used == 4
    # late trigger fires once, even without improvement
    problem.n_evals = 950
    pr.maybe_prune(m, f, False, 6)
    assert pr.used == 6 and pr.late_done
    pr.maybe_prune(m, f, False, 7)
    pr.maybe_prune(m, f, False, 8)
    assert pr.used == 6
