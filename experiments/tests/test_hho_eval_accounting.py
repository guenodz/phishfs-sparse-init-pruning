"""HHO must not spend budget re-scoring a position whose fitness is already known."""
import numpy as np

from phishfs.fs import hho
from phishfs.fs.abhho import ABHHOEnergy
from phishfs.fs.framework import BudgetExhausted


class SpyObjective:
    """Deterministic shifted-sphere objective on a continuous box that logs every call."""

    def __init__(self, max_calls: int, dim: int = 10, lb: float = -5.0, ub: float = 5.0):
        self.dim, self.lb, self.ub = dim, lb, ub
        self.max_calls = max_calls
        self.calls: list[np.ndarray] = []

    @property
    def progress(self) -> float:
        return len(self.calls) / self.max_calls

    def tick(self) -> None:
        pass

    def __call__(self, x: np.ndarray) -> float:
        if len(self.calls) >= self.max_calls:
            raise BudgetExhausted
        x = np.array(x, dtype=float)
        self.calls.append(x)
        return float(np.sum((x - 1.2345) ** 2))


def _run(schedule, seed=0, pop=10, max_calls=300):
    obj = SpyObjective(max_calls)
    try:
        hho.optimize(obj, np.random.default_rng(seed), pop, schedule=schedule)
    except BudgetExhausted:
        pass
    return obj.calls


def test_hho_does_not_reevaluate_unchanged():
    for schedule in (None, ABHHOEnergy(), ABHHOEnergy(use_gamma=False)):
        calls = _run(schedule)
        assert len(calls) == 300
        keys = [c.tobytes() for c in calls]
        # No position is ever scored twice: failed dives leave a hawk unchanged and
        # accepted dives already hold the candidate's fitness.  (300 calls keeps the
        # run short of the late phase where hawks legitimately collapse onto the
        # optimum and several hawks share one position.)
        assert len(set(keys)) == len(keys)
