"""Amendment A: the no-E1 variants <core>_e2 (E2') and <core>_e23 (E2' + E3')."""
import sys

import numpy as np
import pytest
from scipy.special import logit

from phishfs.fs import dbo, registry, so, wo
from phishfs.fs.agents import AgentPool
from phishfs.fs.enhance import Pruner, sparse_init_masks
from phishfs.fs.framework import BudgetExhausted, FSProblem, binarize
from phishfs.fs.registry import ENHANCED, EnhanceCtx, run_enhanced, run_optimizer
from phishfs.methods import parse_method

D_FS = 30
CORES = {"dbo": dbo, "so": so, "wo": wo}


def planted(budget: int) -> FSProblem:
    target = np.random.default_rng(123).random(D_FS) < 0.5
    return FSProblem(err_fn=lambda m: float(np.count_nonzero(m != target)) / D_FS,
                     n_features=D_FS, alpha=0.99, budget=budget)


def _scores():
    return np.random.default_rng(9).random(D_FS)


def _ctx(mid):
    spec = parse_method(mid)
    return EnhanceCtx(scores=_scores(), rho=spec.rho, s=spec.s)


def test_e2_positions_reproduce_agent_masks():
    scores = _scores()
    pool = registry._enhanced_pool("e2", planted(300), np.random.default_rng(0), 20,
                                   EnhanceCtx(scores, 0.25, None))
    assert pool.mode == "plain" and pool.pruner is None
    # rng order: the E2 masks come first from the run rng, then the pool
    masks = sparse_init_masks(scores, 0.25, 20, np.random.default_rng(0))
    a = logit(0.95)
    assert np.allclose(pool.X, np.where(masks, a, -a))
    assert len({tuple(r) for r in pool.X}) > 1      # agents start apart
    rng = np.random.default_rng(1)
    for i in (0, 7, 19):
        draws = np.array([binarize(pool.X[i], rng) for _ in range(4000)])
        assert abs((draws == masks[i]).mean() - 0.95) < 0.01


def test_e23_prune_writes_back_positions():
    scores = _scores()
    prob = planted(300)
    pool = registry._enhanced_pool("e23", prob, np.random.default_rng(0), 20,
                                   EnhanceCtx(scores, 0.25, 0.25))
    assert pool.mode == "plain" and isinstance(pool.pruner, Pruner)
    assert pool.pruner.share == 0.25
    idx, f = pool.best()
    m, x = pool.masks[idx].copy(), pool.X[idx].copy()
    ev = pool.end_iteration(0)            # first call: improved -> pruning runs
    assert ev is not None and ev.idx == idx
    removed = m & ~pool.masks[idx]
    assert removed.any() and not (pool.masks[idx] & ~m).any()
    assert (pool.X[idx][removed] == -6.0).all()
    assert np.array_equal(pool.X[idx][~removed], x[~removed])
    assert pool.fit[idx] == ev.new_f == prob.evaluate(pool.masks[idx]) <= f


@pytest.mark.parametrize("core", sorted(CORES))
@pytest.mark.parametrize("variant", ["e2@r0.25", "e23@r0.10_s0.25"])
def test_core_e2_e23_run(core, variant):
    mid = f"{core}_{variant}"
    res = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, _ctx(mid))
    assert res.n_evals == 300
    assert res.mask.dtype == bool and res.mask.shape == (D_FS,) and res.mask.any()
    again = run_enhanced(mid, planted(300), np.random.default_rng(0), 20, _ctx(mid))
    assert (again.mask == res.mask).all() and again.fitness == res.fitness


def test_registry_entries_e2_e23():
    for c in CORES:
        assert {f"{c}_e2", f"{c}_e23"} <= set(ENHANCED)
    with pytest.raises(ValueError):
        registry._enhanced_pool("e3", planted(100), np.random.default_rng(0), 20,
                                EnhanceCtx(_scores(), 0.25, None))


# Recorded before Amendment A was implemented (commit f4c5820): the plain cores'
# results with no init_positions and no pruner must not change.
PLAIN_GOLDEN = {
    ("dbo", 0): (0.10333333333333335, "011010010001010001100110111000"),
    ("dbo", 1): (0.136, "011110010011000001001000111000"),
    ("so", 0): (0.10333333333333335, "010110010001100001001110111000"),
    ("so", 1): (0.1366666666666667, "011110010000010000001110111101"),
    ("wo", 0): (0.26666666666666666, "010110000001000000001011100000"),
    ("wo", 1): (0.13733333333333334, "011110010111010001001110110100"),
}


@pytest.mark.parametrize("core,seed", sorted(PLAIN_GOLDEN))
def test_plain_baselines_unchanged(core, seed):
    res = run_optimizer(f"{core}_plain", planted(500), np.random.default_rng(seed), 20)
    fit, bits = PLAIN_GOLDEN[(core, seed)]
    assert res.fitness == fit
    assert "".join("1" if b else "0" for b in res.mask) == bits


# -- no core memory keeps the pre-prune position (E3' write-back) -----------------

def _dbo_memory(loc, idx):
    return {"x[idx]": loc["x"][idx], "prev[idx]": loc["prev"][idx]}


def _so_memory(loc, idx):
    return {"xbest_m": loc["xbest_m"], "xbest_f": loc["xbest_f"]}


def _wo_memory(loc, idx):
    return {"best_x": loc["mem"].best_x, "second_x": loc["mem"].second_x}


MEMORY = {"dbo": _dbo_memory, "so": _so_memory, "wo": _wo_memory}


class SpyPool(AgentPool):
    """Inspects the core's frame: right after an accepted write-back prune (which
    memory still holds old_x) and at the next tick (after the core reacted)."""

    def __init__(self, *a, memory, **kw):
        super().__init__(*a, **kw)
        self.memory = memory
        self.event = None
        self.events = self.stale_before = 0
        self.violations = []
        self.fx_checks = 0

    def end_iteration(self, iteration):
        ev = super().end_iteration(iteration)
        if ev is not None:
            loc = sys._getframe(1).f_locals
            self.events += 1
            mem = self.memory(loc, ev.idx)
            if any(np.array_equal(v, ev.old_x) for v in mem.values()):
                self.stale_before += 1
            self.event = ev
        return ev

    def tick(self):
        if self.event is not None:
            ev, self.event = self.event, None
            loc = sys._getframe(1).f_locals
            for name, v in self.memory(loc, ev.idx).items():
                if np.array_equal(v, ev.old_x):
                    self.violations.append(name)
            if "fx" in loc and np.array_equal(loc["x"][ev.idx], ev.new_x):
                self.fx_checks += 1
                if loc["fx"][ev.idx] != ev.new_f:
                    self.violations.append("fx[idx]")
        super().tick()


@pytest.mark.parametrize("core", sorted(CORES))
def test_core_memory_follows_prune_write_back(core):
    scores = _scores()
    events = stale = 0
    for seed in range(6):
        prob = planted(1500)
        rng = np.random.default_rng(seed)
        a = logit(0.95)
        x0 = np.where(sparse_init_masks(scores, 0.25, 20, rng), a, -a)
        if core == "wo":
            # WO moves unconditionally and refreshes Memory before moving, so it
            # holds old_x only when the pruned agent did not move. One shared
            # start makes that happen (migration is a no-op between equal
            # agents); the write-back handling under test does not depend on it.
            x0 = x0[0]
        pool = SpyPool(prob, rng, 20, D_FS, -6.0, 6.0, "plain", init_positions=x0,
                       pruner=Pruner(prob, scores, 0.25, every=1), memory=MEMORY[core])
        with pytest.raises(BudgetExhausted):
            CORES[core].optimize(pool, rng)
        assert pool.violations == [], pool.violations
        events += pool.events
        stale += pool.stale_before
    assert events > 0
    assert stale > 0          # the scenario really occurred: memory held old_x


def test_wo_memory_replace():
    mem = wo.Memory(3)
    mem.update(np.array([[1.0] * 3, [2.0] * 3]), np.array([0.5, 0.7]))
    mem.replace(np.full(3, 1.0), np.array([1.0, -6.0, 1.0]), 0.4)
    assert mem.best_f == 0.4 and np.array_equal(mem.best_x, [1.0, -6.0, 1.0])
    assert mem.second_f == 0.7 and (mem.second_x == 2.0).all()
    mem.replace(np.full(3, 2.0), np.array([2.0, 2.0, -6.0]), 0.3)
    # the replaced second became better than best: the two swap
    assert mem.best_f == 0.3 and np.array_equal(mem.best_x, [2.0, 2.0, -6.0])
    assert mem.second_f == 0.4 and np.array_equal(mem.second_x, [1.0, -6.0, 1.0])


# -- golden: one id of every enhanced family (planted problem, budget 500, rng seed 0,
# MI scores = default_rng(9).random(30)). Recorded at 736e69e (Task 9 start); the
# ga_e entry at the commit that added it. A change here means a behaviour change.
ENHANCED_GOLDEN = {
    "so_e@r0.25_s0.10": (0.23333333333333334, "001100000001010000001100010000", 500),
    "so_e1": (0.202, "011010010111010001001100100000", 500),
    "so_e12@r0.25": (0.26666666666666666, "001100000001010100001100010000", 500),
    "so_e2@r0.25": (0.16866666666666666, "001100010000011001000110111000", 500),
    "so_e23@r0.25_s0.10": (0.13533333333333333, "001100010001000001001100111000", 500),
}


@pytest.mark.parametrize("mid", sorted(ENHANCED_GOLDEN))
def test_enhanced_golden(mid):
    res = run_enhanced(mid, planted(500), np.random.default_rng(0), 20, _ctx(mid))
    fit, bits, n = ENHANCED_GOLDEN[mid]
    assert res.n_evals == n
    assert res.fitness == fit
    assert "".join("1" if b else "0" for b in res.mask) == bits


# ga_e (Task 9), recorded at the commit that added it; budget 100 (the planted problem is
# solved by budget 500, which would pin nothing).
def test_ga_e_golden():
    mid = "ga_e@r0.25_s0.10"
    res = run_enhanced(mid, planted(100), np.random.default_rng(0), 20, _ctx(mid))
    assert res.n_evals == 100
    assert res.fitness == 0.13533333333333333
    assert "".join("1" if b else "0" for b in res.mask) == "001110000001010001000100111000"
