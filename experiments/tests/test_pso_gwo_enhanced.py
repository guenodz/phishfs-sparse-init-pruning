"""Plain bpso/bgwo golden pins and the enhanced PSO (bpso_e23)."""
import numpy as np
import pytest
from scipy.special import logit

from phishfs.fs import gwo, pso, registry
from phishfs.fs.enhance import Pruner, sparse_init_masks
from phishfs.fs.framework import ContinuousObjective, FSProblem
from phishfs.fs.registry import EnhanceCtx, run_enhanced, run_optimizer
from phishfs.methods import parse_method

D_FS = 30


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(123).random(D_FS) < 0.5
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D_FS,
                     n_features=D_FS, alpha=0.99, budget=budget)


def _bits(mask) -> str:
    return "".join("1" if b else "0" for b in mask)


# Recorded from the code before the phase-3 PSO/GWO changes; plain runs must not drift.
GOLDEN = {
    "bpso": ("011100100001010001100110011001", 0.23533333333333334, 300),
    "bgwo": ("011110010001010011001110111010", 0.07133333333333335, 300),
}


def _check_golden(name):
    res = run_optimizer(name, planted(300), np.random.default_rng(0), 20)
    bits, fitness, n_evals = GOLDEN[name]
    assert _bits(res.mask) == bits
    assert res.fitness == fitness
    assert res.n_evals == n_evals


def test_bpso_golden():
    _check_golden("bpso")


def test_bgwo_golden():
    _check_golden("bgwo")


MID = "bpso_e23@r0.25_s0.10"


def _scores():
    return np.random.default_rng(9).random(D_FS)


def _ctx(mid=MID):
    spec = parse_method(mid)
    return EnhanceCtx(scores=_scores(), rho=spec.rho, s=spec.s)


def test_bpso_e23_initial_positions(monkeypatch):
    prob = planted(600)
    seen = []

    class Spy(ContinuousObjective):
        def __call__(self, x):
            seen.append(np.array(x, dtype=float))
            return super().__call__(x)

    monkeypatch.setattr(prob, "continuous", lambda rng: Spy(prob, rng))
    run_enhanced(MID, prob, np.random.default_rng(0), 20, _ctx())
    # masks are drawn from the run rng first; particle i's first evaluated x is row i
    masks = sparse_init_masks(_scores(), 0.25, 20, np.random.default_rng(0))
    a = float(logit(0.95))
    assert len(seen) >= 20
    assert np.allclose(np.array(seen[:20]), np.where(masks, a, -a))
    assert len({tuple(r) for r in seen[:20]}) > 1


def test_bpso_e23_budget_exact(monkeypatch):
    made = []

    class Rec(Pruner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(registry, "Pruner", Rec)
    res = run_enhanced(MID, planted(600), np.random.default_rng(0), 20, _ctx())
    assert res.n_evals == 600
    assert len(made) == 1 and made[0].used > 0 and made[0].share == 0.10
    again = run_enhanced(MID, planted(600), np.random.default_rng(0), 20, _ctx())
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_registry_entry_and_defaults_unchanged():
    assert "bpso_e23" in registry.ENHANCED
    # explicit None arguments reproduce the plain run exactly
    plain = run_optimizer("bpso", planted(300), np.random.default_rng(0), 20)
    prob = planted(300)
    rng = np.random.default_rng(0)
    try:
        pso.optimize(prob.continuous(rng), rng, 20, init_positions=None, pruner=None)
    except registry.BudgetExhausted:
        pass
    assert (prob.best_mask == plain.mask).all() and prob.best_fitness == plain.fitness


def test_pso_writeback_exact_rows_only():
    D = 8
    gbest = np.array([3., -2., 4., 1., -5., 2., -1., 6.])
    old_g = gbest.copy()
    pbest = np.tile(gbest, (5, 1))
    pbest[1, 0] += 1e-12                      # differs by 1e-12: must NOT be updated
    pbest[3] = np.arange(D, dtype=float)      # unrelated row
    pbest_fit = np.array([0.5, 0.5, 0.5, 0.7, 0.5])
    removed = np.zeros(D, bool)
    removed[[0, 2]] = True
    new_g = pso.apply_prune(pbest, pbest_fit, gbest, removed, 0.4)
    expect = old_g.copy()
    expect[[0, 2]] = -6.0
    assert np.array_equal(new_g, expect)
    assert np.array_equal(gbest, old_g)       # input gbest not mutated
    for i in (0, 2, 4):                       # exactly-equal rows follow gbest
        assert np.array_equal(pbest[i], expect) and pbest_fit[i] == 0.4
    assert pbest[1, 0] == old_g[0] + 1e-12 and pbest_fit[1] == 0.5
    assert np.array_equal(pbest[1, 1:], old_g[1:])
    assert np.array_equal(pbest[3], np.arange(D)) and pbest_fit[3] == 0.7
    pbest[0, 0] = 0.0                         # rows are copies, not views of new_g
    assert new_g[0] == -6.0


def test_pso_init_positions_validated():
    prob = planted(100)
    with pytest.raises(ValueError):
        pso.optimize(prob.continuous(np.random.default_rng(0)), np.random.default_rng(0), 20,
                     init_positions=np.zeros((3, D_FS)))


def test_grammar_bpso_e23():
    spec = parse_method("bpso_e23@r0.25_s0.10")
    assert (spec.base, spec.rho, spec.s) == ("bpso_e23", 0.25, 0.10)
    with pytest.raises(ValueError):
        parse_method("bpso_e23")
    with pytest.raises(ValueError):
        parse_method("bpso_e23@r0.25")
    assert parse_method("bgwo_e23@r0.25_s0.10").base == "bgwo_e23"
    with pytest.raises(ValueError):
        parse_method("bgwo_e23")


# --------------------------------------------------------------------------- GWO (bgwo_e23)

MID_G = "bgwo_e23@r0.25_s0.10"


def test_bgwo_e23_initial_positions(monkeypatch):
    prob = planted(600)
    seen = []

    class Spy(ContinuousObjective):
        def __call__(self, x):
            seen.append(np.array(x, dtype=float))
            return super().__call__(x)

    monkeypatch.setattr(prob, "continuous", lambda rng: Spy(prob, rng))
    run_enhanced(MID_G, prob, np.random.default_rng(0), 20, _ctx(MID_G))
    masks = sparse_init_masks(_scores(), 0.25, 20, np.random.default_rng(0))
    a = float(logit(0.95))
    assert len(seen) >= 20
    assert np.allclose(np.array(seen[:20]), np.where(masks, a, -a))
    assert len({tuple(r) for r in seen[:20]}) > 1


def test_bgwo_e23_budget_exact(monkeypatch):
    made = []

    class Rec(Pruner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(registry, "Pruner", Rec)
    res = run_enhanced(MID_G, planted(600), np.random.default_rng(0), 20, _ctx(MID_G))
    assert res.n_evals == 600
    assert len(made) == 1 and made[0].used > 0 and made[0].share == 0.10
    again = run_enhanced(MID_G, planted(600), np.random.default_rng(0), 20, _ctx(MID_G))
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_gwo_registry_entry_and_defaults_unchanged():
    assert "bgwo_e23" in registry.ENHANCED
    plain = run_optimizer("bgwo", planted(300), np.random.default_rng(0), 20)
    prob = planted(300)
    rng = np.random.default_rng(0)
    try:
        gwo.optimize(prob.continuous(rng), rng, 20, init_positions=None, pruner=None)
    except registry.BudgetExhausted:
        pass
    assert (prob.best_mask == plain.mask).all() and prob.best_fitness == plain.fitness


def test_gwo_init_positions_validated():
    prob = planted(100)
    with pytest.raises(ValueError):
        gwo.optimize(prob.continuous(np.random.default_rng(0)), np.random.default_rng(0), 20,
                     init_positions=np.zeros((3, D_FS)))


def test_gwo_writeback_resorts_leaders():
    a = np.array([3., -2., 4., 1., -5., 2.])
    c = np.array([1., 1., -1., -1., 2., 2.])
    leaders = [(0.30, a), (0.33, c), (0.34, a.copy())]   # delta is exactly the old alpha
    removed = np.array([True, False, True, False, False, False])
    out = gwo.apply_prune(leaders, removed, 0.20)
    expect = a.copy()
    expect[[0, 2]] = -6.0
    assert [f for f, _ in out] == [0.20, 0.20, 0.33]           # sorted, tie keeps alpha first
    assert np.array_equal(out[0][1], expect) and np.array_equal(out[1][1], expect)
    assert np.array_equal(out[2][1], c)
    assert out[0][1] is not out[1][1]                          # leaders are independent copies
    # inputs untouched
    assert [f for f, _ in leaders] == [0.30, 0.33, 0.34]
    assert np.array_equal(leaders[0][1], a) and a[0] == 3.0
    # beta/delta that merely resemble alpha are left alone
    near = a.copy()
    near[0] += 1e-12
    out = gwo.apply_prune([(0.30, a), (0.31, near), (0.32, c)], removed, 0.25)
    assert [f for f, _ in out] == [0.25, 0.31, 0.32]
    assert np.array_equal(out[1][1], near)


def test_grammar_bgwo_e23():
    spec = parse_method("bgwo_e23@r0.25_s0.10")
    assert (spec.base, spec.rho, spec.s) == ("bgwo_e23", 0.25, 0.10)
    for bad in ("bgwo_e23", "bgwo_e23@r0.25", "bgwo@r0.25_s0.10"):
        with pytest.raises(ValueError):
            parse_method(bad)


# ------------------------------------------- prune wiring at optimizer level (PSO and GWO)

class RecRng:
    """Generator proxy recording every ``random`` draw (the optimizers' update draws)."""

    def __init__(self, seed):
        self._g = np.random.default_rng(seed)
        self.draws = []

    def random(self, size=None):
        out = self._g.random(size)
        self.draws.append(np.array(out))
        return out

    def __getattr__(self, name):
        return getattr(self._g, name)


class StubPruner:
    """Removes the first selected feature of the incumbent on its first call only."""

    def __init__(self):
        self.calls = []

    def maybe_prune(self, mask, fitness, improved, iteration):
        mask = np.asarray(mask, dtype=bool)
        self.calls.append((mask.copy(), fitness, improved, iteration))
        if len(self.calls) > 1:
            return mask, fitness
        new = mask.copy()
        new[np.flatnonzero(mask)[0]] = False
        return new, fitness


def _snapshot(arg):
    if isinstance(arg, np.ndarray):
        return arg.copy()
    if isinstance(arg, list):
        return [(f, p.copy()) for f, p in arg]
    return arg


def _run_wired(module, monkeypatch):
    """Run ``module.optimize`` (pop 20) with the stub pruner and a spying ``apply_prune``;
    return (stub, helper calls with argument snapshots, evaluated xs, X0, rng draws)."""
    helper_calls = []
    real = module.apply_prune

    def spy(*args):
        helper_calls.append([_snapshot(a) for a in args])
        return real(*args)

    monkeypatch.setattr(module, "apply_prune", spy)
    prob = planted(200)
    seen = []

    class Spy(ContinuousObjective):
        def __call__(self, x):
            seen.append(np.array(x, dtype=float))
            return super().__call__(x)

    X0 = np.random.default_rng(5).uniform(-6, 6, size=(20, D_FS))
    rng = RecRng(0)
    stub = StubPruner()
    try:
        module.optimize(Spy(prob, np.random.default_rng(1)), rng, 20,
                        init_positions=X0, pruner=stub)
    except registry.BudgetExhausted:
        pass
    return stub, helper_calls, seen, X0, rng.draws


def test_pso_prune_writeback_wired_into_next_iteration(monkeypatch):
    stub, calls, seen, X0, draws = _run_wired(pso, monkeypatch)
    assert len(stub.calls) >= 2 and stub.calls[0][2] is True
    old_mask, best_f = stub.calls[0][0], stub.calls[0][1]
    idx = np.flatnonzero(old_mask)[0]
    assert len(calls) == 1                      # exactly one accepted prune -> one helper call
    pbest_in, _fit_in, gbest_in, removed, new_f = calls[0]
    expect_removed = np.zeros(D_FS, bool)
    expect_removed[idx] = True                  # == old_mask & ~new_mask
    assert np.array_equal(removed, expect_removed) and new_f == best_f
    # expected state after the write-back, derived independently of the helper
    g_exp = gbest_in.copy()
    g_exp[idx] = -6.0
    assert g_exp[idx] != gbest_in[idx]
    p_exp = np.array([g_exp if np.array_equal(r, gbest_in) else r for r in pbest_in])
    assert not np.array_equal(p_exp, pbest_in)
    r1, r2 = draws[0], draws[1]                 # iteration 1 update (V starts at 0)
    V = np.clip(2.0 * r1 * (p_exp - X0) + 2.0 * r2 * (g_exp - X0), -6.0, 6.0)
    X1 = np.clip(X0 + V, -6.0, 6.0)
    changed = np.any(X1 != X0, axis=1)
    assert len(seen) >= 20 + changed.sum()
    assert np.array_equal(np.array(seen[20:20 + changed.sum()]), X1[changed])


def test_gwo_prune_writeback_wired_into_next_iteration(monkeypatch):
    stub, calls, seen, X0, draws = _run_wired(gwo, monkeypatch)
    assert len(stub.calls) >= 2 and stub.calls[0][2] is True
    old_mask, best_f = stub.calls[0][0], stub.calls[0][1]
    idx = np.flatnonzero(old_mask)[0]
    assert len(calls) == 1
    leaders_in, removed, new_f = calls[0]
    expect_removed = np.zeros(D_FS, bool)
    expect_removed[idx] = True
    assert np.array_equal(removed, expect_removed) and new_f == best_f
    alpha_in = leaders_in[0][1]
    new_alpha = alpha_in.copy()
    new_alpha[idx] = -6.0
    assert new_alpha[idx] != alpha_in[idx]
    exp = [(new_f, new_alpha) if np.array_equal(p, alpha_in) else (f, p) for f, p in leaders_in]
    exp.sort(key=lambda t: t[0])                # stable
    a, k = 2.0, 0                               # iteration 1 has tau = 0, hence a = 2
    X1 = np.empty_like(X0)
    for i in range(20):
        acc = np.zeros(D_FS)
        for _, lead in exp:
            A = 2.0 * a * draws[k] - a
            C = 2.0 * draws[k + 1]
            k += 2
            acc += lead - A * np.abs(C * lead - X0[i])
        X1[i] = acc / 3
    X1 = np.clip(X1, -6.0, 6.0)
    changed = np.any(X1 != X0, axis=1)
    assert len(seen) >= 20 + changed.sum()
    assert np.array_equal(np.array(seen[20:20 + changed.sum()]), X1[changed])
