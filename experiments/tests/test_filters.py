import numpy as np
from sklearn.datasets import make_classification

from phishfs.fs.filters import all_features, l1_select, mi_select
from phishfs.fs.framework import FSProblem
from phishfs.fs.registry import FILTERS, OPTIMIZERS


def _data():
    return make_classification(
        n_samples=2000, n_features=40, n_informative=5, n_redundant=0,
        n_repeated=0, shuffle=False, random_state=0)


def test_mi_picks_k_minimizing_fitness():
    X, y = _data()

    def err_fn(mask):
        return 0.0 if mask[:5].all() else 0.5

    problem = FSProblem(err_fn, 40, alpha=0.99, budget=10_000)
    mi_select(problem, X, y, seed=0)
    # Informative column 3 is only weakly marginal (MI rank 6, behind a noise
    # column), so the smallest grid k holding all 5 is 10, not 5. The filter must
    # pick exactly that k: smaller misses a feature, larger pays for extra size.
    assert problem.best_mask[:5].all()
    assert problem.best_mask.sum() == 10
    # k = 5, 10, ..., 35, then D = 40
    assert problem.n_evals == 8


def test_mi_small_D_evaluates_only_all():
    X, y = _data()
    X = X[:, :4]
    problem = FSProblem(lambda m: 0.1, 4, alpha=0.99, budget=100)
    mi_select(problem, X, y, seed=0)
    assert problem.n_evals == 1
    assert problem.best_mask.all()


def test_l1_skips_empty_masks():
    X, y = _data()
    problem = FSProblem(lambda m: 0.1, 40, alpha=0.99, budget=10_000)
    l1_select(problem, X, y, seed=0, Cs=[1e-6, 1.0])
    assert problem.n_evals == 1
    assert problem.best_mask.any()


def test_l1_does_not_reevaluate_identical_masks():
    X, y = _data()
    problem = FSProblem(lambda m: 0.1, 40, alpha=0.99, budget=10_000)
    l1_select(problem, X, y, seed=0, Cs=[1.0, 1.0, 1.0])
    assert problem.n_evals == 1


def test_l1_default_grid_runs():
    X, y = _data()
    problem = FSProblem(lambda m: 0.1, 40, alpha=0.99, budget=10_000)
    l1_select(problem, X, y, seed=0)
    assert 1 <= problem.n_evals <= 9
    assert problem.best_mask.any()


def test_all_features():
    m = all_features(7)
    assert m.dtype == bool and m.shape == (7,) and m.all()


def test_filters_registry_separate_from_optimizers():
    assert set(FILTERS) == {"mi", "l1lr"}
    assert FILTERS["mi"] is mi_select and FILTERS["l1lr"] is l1_select
    assert not set(FILTERS) & set(OPTIMIZERS)
