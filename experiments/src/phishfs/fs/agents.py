"""Shared agent state for the bio-inspired cores (DBO, SO, WO).

A core is written once against ``AgentPool``; the pool decides how a candidate
continuous position becomes a fitness:

``continuous``  benchmark objective, fitness = objective(x) (sanity checks).
``plain``       phase-1 S-shaped stochastic binarization of the clipped
                position, ``binarize(clip(x), rng)``, at every evaluation.
``e1``          E1: the candidate mask is a V-shaped flip of the agent's own
                mask driven by the step, ``v_flip(mask_i, x_new - x_i, rng)``.

All evaluations go through the objective, so budget accounting is shared. A
candidate whose clipped position equals the agent's current position spends no
evaluation and returns the stored fitness (as the phase-1 optimizers do).
Greedy cores use ``try_move`` then ``accept``/``reject`` (position and mask are
committed or discarded together); unconditional cores use ``move``.

Amendment A (``<core>_e2`` / ``<core>_e23``, plain mode):
* ``init_positions`` (E2') replaces the U(lb, ub) initial positions; masks are
  still drawn by the plain binarization at evaluation.
* E3' write-back: when ``end_iteration`` accepts a pruned mask for the best
  agent, the positions of the removed features are set to ``lb`` and a
  ``PruneEvent`` is returned so a core can refresh positions it stores itself.
  In e1 mode positions are not touched (spec section 5) and ``end_iteration``
  returns None, as it does whenever no pruned mask is accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from phishfs.fs.enhance import Pruner, v_flip
from phishfs.fs.framework import FSProblem, binarize

MODES = ("continuous", "plain", "e1")


def _readonly(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.flags.writeable = False
    return v


@dataclass(frozen=True)
class PruneEvent:
    """An accepted E3' write-back on agent ``idx``: its position went from
    ``old_x`` to ``new_x`` (copies) and its fitness became ``new_f``."""
    idx: int
    old_x: np.ndarray
    new_x: np.ndarray
    new_f: float


class AgentPool:
    def __init__(self, objective, rng: np.random.Generator, pop_size: int, dim: int,
                 lb: float, ub: float, mode: Literal["continuous", "plain", "e1"],
                 init_masks: np.ndarray | None = None,
                 pruner: Pruner | None = None,
                 init_positions: np.ndarray | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        is_problem = isinstance(objective, FSProblem)
        if mode == "continuous":
            if is_problem or not all(hasattr(objective, a)
                                     for a in ("__call__", "tick", "progress")):
                raise ValueError("continuous mode needs a benchmark objective "
                                 "with __call__, tick and progress")
        else:
            if not is_problem:
                raise ValueError(f"mode {mode!r} needs an FSProblem")
            if objective.n_features != dim:
                raise ValueError(f"dim {dim} != problem.n_features "
                                 f"{objective.n_features}")
        if init_masks is not None:
            if mode != "e1":
                raise ValueError("init_masks is only valid in e1 mode")
            init_masks = np.asarray(init_masks, dtype=bool)
            if init_masks.shape != (pop_size, dim) or not init_masks.any(axis=1).all():
                raise ValueError(f"init_masks must be a ({pop_size}, {dim}) array "
                                 "with no empty row")
        if init_positions is not None:
            if mode != "plain":
                raise ValueError("init_positions is only valid in plain mode")
            init_positions = np.asarray(init_positions, dtype=float)
            if init_positions.shape == (dim,):
                init_positions = np.tile(init_positions, (pop_size, 1))
            if init_positions.shape != (pop_size, dim):
                raise ValueError(f"init_positions must have shape ({pop_size}, {dim}) "
                                 f"or ({dim},), got {init_positions.shape}")
        if pruner is not None and mode == "continuous":
            raise ValueError("a pruner needs masks (plain or e1 mode)")

        self.objective = objective
        self.rng = rng
        self.mode = mode
        self.pop_size, self.dim, self.lb, self.ub = pop_size, dim, lb, ub
        self.pruner = pruner
        self._pending: dict[int, tuple[np.ndarray, np.ndarray | None, float]] = {}
        self._last_best = None  # best fitness at the previous end_iteration

        if init_positions is None:
            self._X = rng.uniform(lb, ub, (pop_size, dim))
        else:
            self._X = np.clip(init_positions, lb, ub)  # a new array
        self._fit = np.full(pop_size, np.inf)
        self._masks = None if mode == "continuous" else np.zeros((pop_size, dim), bool)
        # Evaluate in index order; the mask draw (if any) precedes each evaluation.
        for i in range(pop_size):
            if mode == "continuous":
                self._fit[i] = objective(np.clip(self._X[i], lb, ub))
                continue
            if init_masks is not None:
                mask = init_masks[i].copy()
            else:
                mask = binarize(np.clip(self._X[i], lb, ub), rng)
            self._fit[i] = objective.evaluate(mask)
            self._masks[i] = mask

    # -- state views -----------------------------------------------------
    @property
    def X(self) -> np.ndarray:
        return _readonly(self._X)

    @property
    def fit(self) -> np.ndarray:
        return _readonly(self._fit)

    @property
    def masks(self) -> np.ndarray | None:
        return None if self._masks is None else _readonly(self._masks)

    @property
    def progress(self) -> float:
        return self.objective.progress

    def tick(self) -> None:
        self.objective.tick()

    def best(self) -> tuple[int, float]:
        i = int(np.argmin(self._fit))  # ties: lowest index
        return i, float(self._fit[i])

    # -- moves -----------------------------------------------------------
    def try_move(self, i: int, x_new: np.ndarray) -> float:
        """Evaluate a candidate position for agent i and remember it as pending."""
        x = np.clip(np.asarray(x_new, dtype=float), self.lb, self.ub)
        if np.array_equal(x, self._X[i]):
            mask = None if self._masks is None else self._masks[i].copy()
            f = float(self._fit[i])
            self._pending[i] = (x, mask, f)
            return f
        if self.mode == "continuous":
            mask, f = None, float(self.objective(x))
        else:
            if self.mode == "plain":
                mask = binarize(x, self.rng)
            else:
                mask = v_flip(self._masks[i], x - self._X[i], self.rng)
            f = float(self.objective.evaluate(mask))
        self._pending[i] = (x, mask, f)
        return f

    def accept(self, i: int) -> None:
        if i not in self._pending:
            raise RuntimeError(f"agent {i} has no pending move")
        x, mask, f = self._pending.pop(i)
        self._X[i] = x
        self._fit[i] = f
        if mask is not None:
            self._masks[i] = mask

    def reject(self, i: int) -> None:
        if i not in self._pending:
            raise RuntimeError(f"agent {i} has no pending move")
        del self._pending[i]

    def move(self, i: int, x_new: np.ndarray) -> float:
        f = self.try_move(i, x_new)
        self.accept(i)
        return f

    # -- per-iteration hook ------------------------------------------------
    def end_iteration(self, iteration: int) -> PruneEvent | None:
        """Run the pruner on the global best (if any) and record the best fitness.

        An accepted pruned mask (fitness not worse, mask changed) replaces the
        best agent's mask and fitness. In plain mode the removed features'
        positions are also set to ``lb`` (E3') and a ``PruneEvent`` is
        returned; otherwise the result is None.
        """
        idx, f = self.best()
        event = None
        if self.pruner is not None:
            improved = self._last_best is None or f < self._last_best
            new_mask, new_f = self.pruner.maybe_prune(
                self._masks[idx].copy(), f, improved, iteration)
            new_mask = np.asarray(new_mask, dtype=bool)
            if new_f <= f and not np.array_equal(new_mask, self._masks[idx]):
                if self.mode == "plain":
                    old_x = self._X[idx].copy()
                    self._X[idx, self._masks[idx] & ~new_mask] = self.lb
                    event = PruneEvent(idx, old_x, self._X[idx].copy(), float(new_f))
                self._masks[idx] = new_mask
                self._fit[idx] = new_f
        self._last_best = self.best()[1]
        return event
