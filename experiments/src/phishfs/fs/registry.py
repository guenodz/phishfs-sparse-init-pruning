"""Optimizer registry and the single entry point used to run a method."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from phishfs.fs import dbo, ga, gwo, hho, pso, so, ssa, wo, woa
from phishfs.fs.abhho import ABHHOEnergy
from phishfs.fs.agents import AgentPool
from phishfs.fs.enhance import Pruner, sparse_init_masks
from phishfs.fs.filters import l1_select, mi_select
from phishfs.fs.framework import BudgetExhausted, FSProblem, FSResult
from phishfs.methods import parse_method

OPTIMIZERS: dict[str, Callable[[FSProblem, np.random.Generator, int], None]] = {
    "bhho": lambda p, rng, n: hho.optimize(p.continuous(rng), rng, n),
    "abhho": lambda p, rng, n: hho.optimize(
        p.continuous(rng), rng, n, schedule=ABHHOEnergy()),
    "bhho_xi": lambda p, rng, n: hho.optimize(
        p.continuous(rng), rng, n, schedule=ABHHOEnergy(use_gamma=False)),
    "ga": lambda p, rng, n: ga.optimize(p, rng, n),
    "bpso": lambda p, rng, n: pso.optimize(p.continuous(rng), rng, n),
    "bgwo": lambda p, rng, n: gwo.optimize(p.continuous(rng), rng, n),
    "bwoa": lambda p, rng, n: woa.optimize(p.continuous(rng), rng, n),
    "bssa": lambda p, rng, n: ssa.optimize(p.continuous(rng), rng, n),
    "dbo_plain": lambda p, rng, n: dbo.optimize(_plain_pool(p, rng, n), rng),
    "so_plain": lambda p, rng, n: so.optimize(_plain_pool(p, rng, n), rng),
    "wo_plain": lambda p, rng, n: wo.optimize(_plain_pool(p, rng, n), rng),
}

# Search range of the bio-inspired cores' positions (phase-1 constraint).
POS_LB, POS_UB = -6.0, 6.0
# E2' (Amendment A): |x0| = logit(0.95), so S(x0) = 0.95 for a selected bit.
E2_AGREE = 0.95
E2_POS = float(np.log(E2_AGREE / (1.0 - E2_AGREE)))


def _e2_positions(masks: np.ndarray) -> np.ndarray:
    """E2' initial positions: +logit(0.95) where the mask selects, -logit(0.95) elsewhere."""
    return np.where(masks, E2_POS, -E2_POS)


def _plain_pool(problem: FSProblem, rng: np.random.Generator, pop_size: int) -> AgentPool:
    return AgentPool(problem, rng, pop_size, problem.n_features, POS_LB, POS_UB, "plain")


@dataclass
class EnhanceCtx:
    """Inputs of the enhanced variants: MI scores of the fit split, E2 density
    rho (``_e``/``_e12``/``_e2``/``_e23``) and E3 pruning share s (``_e``/``_e23``);
    None when unused."""
    scores: np.ndarray
    rho: float | None
    s: float | None


def _enhanced_pool(variant: str, problem: FSProblem, rng: np.random.Generator,
                   pop_size: int, ctx: EnhanceCtx) -> AgentPool:
    """``e`` = E1 + E2(rho) + E3(s); ``e12`` = E1 + E2(rho); ``e1`` = E1 only.

    Amendment A (plain S-shaped binarization, no E1): ``e2`` = E2'(rho): each
    agent i draws its own E2 sparse mask m_i (``sparse_init_masks``, same
    probabilities as E2) and starts at x0_ij = +logit(0.95) if m_ij else
    -logit(0.95), so its plain binarization agrees with m_i bit-wise with
    probability 0.95; ``e23`` = E2'(rho) + E3'(s), pruning written back into
    the position by the pool. rng order: the masks are drawn from the run rng
    first, then the pool is built (its per-agent binarizations follow).
    """
    if variant in ("e2", "e23"):
        masks = sparse_init_masks(ctx.scores, ctx.rho, pop_size, rng)
        x0 = _e2_positions(masks)
        pruner = Pruner(problem, ctx.scores, ctx.s) if variant == "e23" else None
        return AgentPool(problem, rng, pop_size, problem.n_features, POS_LB, POS_UB,
                         "plain", pruner=pruner, init_positions=x0)
    if variant not in ("e", "e1", "e12"):
        raise ValueError(f"unknown enhanced variant {variant!r}")
    init_masks = pruner = None
    if variant in ("e", "e12"):
        init_masks = sparse_init_masks(ctx.scores, ctx.rho, pop_size, rng)
    if variant == "e":
        pruner = Pruner(problem, ctx.scores, ctx.s)
    return AgentPool(problem, rng, pop_size, problem.n_features, POS_LB, POS_UB, "e1",
                     init_masks, pruner)


def _enhanced(core: Callable[[AgentPool, np.random.Generator], None], variant: str):
    def run(p: FSProblem, rng: np.random.Generator, n: int, ctx: EnhanceCtx) -> None:
        core(_enhanced_pool(variant, p, rng, n, ctx), rng)
    return run


def _ga_e(p: FSProblem, rng: np.random.Generator, n: int, ctx: EnhanceCtx) -> None:
    """``ga_e`` = GA + E2(rho) + E3(s), no E1 (the GA works on bitstrings directly):
    the initial population is ``sparse_init_masks`` (drawn from the run rng first), and
    the pruner acts on each generation's best individual."""
    masks = sparse_init_masks(ctx.scores, ctx.rho, n, rng)
    ga.optimize(p, rng, n, init_masks=masks, pruner=Pruner(p, ctx.scores, ctx.s))


def _bpso_e23(p: FSProblem, rng: np.random.Generator, n: int, ctx: EnhanceCtx) -> None:
    """``bpso_e23`` = BPSO + E2' + E3': each particle starts at ±logit(0.95) of its own
    ``sparse_init_masks`` row (masks drawn from the run rng first) and the pruner acts on
    the best-ever mask, written back into gbest/pbest (``pso.apply_prune``)."""
    masks = sparse_init_masks(ctx.scores, ctx.rho, n, rng)
    pso.optimize(p.continuous(rng), rng, n, init_positions=_e2_positions(masks),
                 pruner=Pruner(p, ctx.scores, ctx.s))


def _bgwo_e23(p: FSProblem, rng: np.random.Generator, n: int, ctx: EnhanceCtx) -> None:
    """``bgwo_e23`` = BGWO + E2' + E3': each wolf starts at ±logit(0.95) of its own
    ``sparse_init_masks`` row (masks drawn from the run rng first) and the pruner acts on
    the best-ever mask, written back into alpha/beta/delta (``gwo.apply_prune``)."""
    masks = sparse_init_masks(ctx.scores, ctx.rho, n, rng)
    gwo.optimize(p.continuous(rng), rng, n, init_positions=_e2_positions(masks),
                 pruner=Pruner(p, ctx.scores, ctx.s))


# Enhanced variants of the cores: called as f(problem, rng, pop_size, ctx).
ENHANCED: dict[str, Callable[[FSProblem, np.random.Generator, int, EnhanceCtx], None]] = {
    "dbo_e": _enhanced(dbo.optimize, "e"),
    "dbo_e1": _enhanced(dbo.optimize, "e1"),
    "dbo_e12": _enhanced(dbo.optimize, "e12"),
    "so_e": _enhanced(so.optimize, "e"),
    "so_e1": _enhanced(so.optimize, "e1"),
    "so_e12": _enhanced(so.optimize, "e12"),
    "wo_e": _enhanced(wo.optimize, "e"),
    "wo_e1": _enhanced(wo.optimize, "e1"),
    "wo_e12": _enhanced(wo.optimize, "e12"),
    # Amendment A: no E1
    "dbo_e2": _enhanced(dbo.optimize, "e2"),
    "dbo_e23": _enhanced(dbo.optimize, "e23"),
    "so_e2": _enhanced(so.optimize, "e2"),
    "so_e23": _enhanced(so.optimize, "e23"),
    "wo_e2": _enhanced(wo.optimize, "e2"),
    "wo_e23": _enhanced(wo.optimize, "e23"),
    # Spec section 9: GA with E2 + E3
    "ga_e": _ga_e,
    # Phase 3: E2' + E3' on the phase-1 PSO and GWO
    "bpso_e23": _bpso_e23,
    "bgwo_e23": _bgwo_e23,
}

# Non-metaheuristic baselines: called as f(problem, X_fit, y_fit, seed). Kept
# separate from OPTIMIZERS (different signature).
FILTERS: dict[str, Callable[..., None]] = {"mi": mi_select, "l1lr": l1_select}


def run_optimizer(name: str, problem: FSProblem, rng: np.random.Generator,
                  pop_size: int) -> FSResult:
    start = time.perf_counter()
    try:
        OPTIMIZERS[name](problem, rng, pop_size)
    except BudgetExhausted:
        pass
    return problem.to_result(time.perf_counter() - start)


def run_enhanced(mid: str, problem: FSProblem, rng: np.random.Generator, pop_size: int,
                 ctx: EnhanceCtx) -> FSResult:
    """Run an enhanced method id (e.g. ``dbo_e@r0.10_s0.25``); ctx.rho / ctx.s must
    equal the id's parameters."""
    spec = parse_method(mid)
    if spec.base not in ENHANCED:
        raise ValueError(f"{mid!r} is not an enhanced method")
    if (ctx.rho, ctx.s) != (spec.rho, spec.s):
        raise ValueError(f"ctx (rho={ctx.rho}, s={ctx.s}) does not match {mid!r}")
    start = time.perf_counter()
    try:
        ENHANCED[spec.base](problem, rng, pop_size, ctx)
    except BudgetExhausted:
        pass
    return problem.to_result(time.perf_counter() - start)
