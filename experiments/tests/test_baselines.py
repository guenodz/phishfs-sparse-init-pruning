import numpy as np
import pytest

from phishfs.fs import ga, gwo, pso, ssa, woa
from phishfs.fs.framework import BudgetExhausted, FSProblem
from phishfs.fs.registry import OPTIMIZERS, run_optimizer

BASELINES = ["ga", "bpso", "bgwo", "bwoa", "bssa"]
D = 40


def test_pso_inertia():
    assert pso.pso_inertia(0) == 0.9
    assert pso.pso_inertia(1) == pytest.approx(0.4)


def test_gwo_a():
    assert gwo.gwo_a(0) == 2
    assert gwo.gwo_a(1) == 0


def test_woa_a():
    assert woa.woa_a(0) == 2
    assert woa.woa_a(1) == 0


def test_ssa_c1():
    assert ssa.ssa_c1(0) == 2
    assert ssa.ssa_c1(1) == pytest.approx(2 * np.exp(-16))


def test_ga_mutation_rate():
    assert ga.mutation_rate(40) == 0.025


def test_registered():
    for name in BASELINES:
        assert name in OPTIMIZERS


class _SpyProblem(FSProblem):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tick_evals: list[int] = []

    def tick(self):
        self.tick_evals.append(self.n_evals)


def _spy(budget: int) -> _SpyProblem:
    target = np.random.default_rng(5).random(D) < 0.5
    target[0] = True
    return _SpyProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D,
                       n_features=D, alpha=0.99, budget=budget)


@pytest.mark.parametrize("name", BASELINES)
def test_one_tick_per_iteration(name):
    p = _spy(400)
    run_optimizer(name, p, np.random.default_rng(0), 20)
    t = p.tick_evals
    assert t[0] == 0 and len(t) >= 3
    steps = np.diff(t)
    assert steps[0] == 20                    # whole initial population evaluated once
    assert (steps <= 20).all()               # never more than N evaluations per iteration
    if name == "ga":
        assert (steps[1:] <= 19).all()       # elite keeps its stored fitness


def test_ga_initial_population_valid_and_repaired():
    rng = np.random.default_rng(0)
    pop = ga.init_population(rng, 50, 3)     # tiny D forces empty masks
    assert pop.dtype == bool and pop.shape == (50, 3) and pop.any(axis=1).all()


def test_ga_uniform_crossover_and_mutation_shapes():
    rng = np.random.default_rng(0)
    p1 = np.ones(D, bool)
    p2 = np.zeros(D, bool)
    child = ga.make_child(p1, p2, rng, p_c=1.0, p_m=0.0)
    assert child.shape == (D,) and child.any()
    assert 0 < child.sum() < D               # both parents contribute
    same = ga.make_child(p1, p2, rng, p_c=0.0, p_m=0.0)
    assert (same == p1).all()
    flipped = ga.make_child(p1, p2, rng, p_c=0.0, p_m=1.0)
    assert flipped.any()                     # all-flip of ones is empty -> repaired
    assert flipped.sum() == 1


def test_ga_spends_exactly_n_minus_1_per_generation():
    # Only the elite keeps its stored fitness; every child is evaluated (cache hits cost budget).
    p = _spy(20 + 19 * 12)
    run_optimizer("ga", p, np.random.default_rng(0), 20)
    steps = np.diff(p.tick_evals)  # last tick fires at budget exhaustion
    assert len(steps) == 13 and steps[0] == 20
    assert (steps[1:] == 19).all()
    assert p.n_evals == 20 + 19 * 12


# -- ga.optimize(init_masks=, pruner=) and ga_e (spec section 9) ----------------

class _RecordingProblem(FSProblem):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seen: list[np.ndarray] = []

    def evaluate(self, mask):
        self.seen.append(np.array(mask, dtype=bool))
        return super().evaluate(mask)


PD = 30  # planted problem of the other optimizer tests


def _planted(budget: int, cls=FSProblem) -> FSProblem:
    target = np.random.default_rng(123).random(PD) < 0.5   # same planted problem as the others
    return cls(err_fn=lambda m: float(np.count_nonzero(m != target)) / PD,
               n_features=PD, alpha=0.99, budget=budget)


def _bits(mask) -> str:
    return "".join("1" if b else "0" for b in mask)


# Recorded at 736e69e, before ga.optimize gained init_masks / pruner: defaults must not move.
GA_DEFAULT_GOLDEN = {
    0: (0.16999999999999998, "111110010001110001100100111000"),
    1: (0.16999999999999998, "111110110000010101001010111000"),
}


@pytest.mark.parametrize("seed", sorted(GA_DEFAULT_GOLDEN))
def test_ga_default_unchanged(seed):
    prob = _planted(100)
    run_optimizer("ga", prob, np.random.default_rng(seed), 20)
    res = prob.to_result(0.0)
    fit, bits = GA_DEFAULT_GOLDEN[seed]
    assert res.n_evals == 100 and res.fitness == fit and _bits(res.mask) == bits


def test_ga_e_uses_sparse_init_and_pruner():
    from phishfs.fs.enhance import Pruner, sparse_init_masks
    scores = np.random.default_rng(9).random(PD)
    rho = 0.25
    # init_masks are the initial population (no Bernoulli draw), evaluated in order
    masks = sparse_init_masks(scores, rho, 20, np.random.default_rng(3))
    prob = _planted(20, _RecordingProblem)
    run_optimizer_ga = lambda **kw: ga.optimize(prob, np.random.default_rng(0), 20, **kw)  # noqa: E731
    with pytest.raises(BudgetExhausted):
        run_optimizer_ga(init_masks=masks)
    assert np.array_equal(np.array(prob.seen[:20]), masks)
    assert abs(np.mean([m.sum() for m in prob.seen]) - rho * PD) <= 0.1 * PD

    # through the registry: sparse start and a pruner that actually spends evaluations
    from phishfs.fs import registry
    ctx = registry.EnhanceCtx(scores, rho, 0.25)
    prob = _planted(300, _RecordingProblem)
    holder = {}
    orig = registry.Pruner

    def spy(*a, **k):
        holder["p"] = orig(*a, **k)
        return holder["p"]

    registry.Pruner = spy
    try:
        res = registry.run_enhanced("ga_e@r0.25_s0.25", prob, np.random.default_rng(0), 20, ctx)
    finally:
        registry.Pruner = orig
    first = np.array(prob.seen[:20])
    assert abs(first.sum(axis=1).mean() - rho * PD) <= 0.1 * PD
    assert 0 < holder["p"].used <= int(0.25 * 300)
    assert res.n_evals == 300 and res.mask.any()


def test_ga_pruner_replaces_elite_when_not_worse():
    """A pruned best replaces the elite (mask and stored fitness) and is carried forward."""
    class FakePruner:
        used = 0

        def __init__(self):
            self.calls = []

        def maybe_prune(self, mask, fitness, improved, iteration):
            self.calls.append((mask.copy(), fitness, improved, iteration))
            self.used += 1
            out = mask.copy()
            j = int(np.flatnonzero(out)[-1])
            out[j] = False
            if not out.any():
                return mask, fitness
            return out, fitness - 0.001          # strictly better pruned mask

    pr = FakePruner()
    prob = _planted(20 + 19 * 3, _RecordingProblem)
    with pytest.raises(BudgetExhausted):
        ga.optimize(prob, np.random.default_rng(0), 20, pruner=pr)
    assert len(pr.calls) >= 3
    assert pr.calls[0][2] is True and pr.calls[0][3] == 0     # first generation: improved
    # the pruned best (stored fitness f - 0.001) is the next generation's elite, so the
    # next generation's best is at most that; ``improved`` compares with the post-prune best
    bests = [c[1] for c in pr.calls]
    for k in range(1, len(pr.calls)):
        assert bests[k] <= bests[k - 1] - 0.001 + 1e-12
        assert pr.calls[k][2] == (bests[k] < bests[k - 1] - 0.001)


def test_ga_pruner_rejected_when_worse():
    class WorsePruner:
        used = 0

        def maybe_prune(self, mask, fitness, improved, iteration):
            out = mask.copy()
            out[int(np.flatnonzero(out)[0])] = False
            return (out if out.any() else mask), fitness + 0.5

    prob = _planted(20 + 19 * 2, _RecordingProblem)
    plain = _planted(20 + 19 * 2, _RecordingProblem)
    with pytest.raises(BudgetExhausted):
        ga.optimize(prob, np.random.default_rng(4), 20, pruner=WorsePruner())
    with pytest.raises(BudgetExhausted):
        ga.optimize(plain, np.random.default_rng(4), 20)
    assert [m.tobytes() for m in prob.seen] == [m.tobytes() for m in plain.seen]


def test_ga_e_requires_rho_and_s():
    from phishfs.methods import parse_method
    with pytest.raises(ValueError):
        parse_method("ga_e")
    with pytest.raises(ValueError):
        parse_method("ga_e@r0.25")
