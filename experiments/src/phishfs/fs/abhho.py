"""ABHHO escape-energy schedule (spec section 6.3).

E(tau) = 2*E0 * [(1 - tau) + |xi(tau)| * gamma], with an oscillation xi and a
stagnation-feedback factor gamma driven by the best-so-far fitness.
"""
from __future__ import annotations

from collections import deque
from math import exp, pi, sin

from phishfs.fs.hho import EnergySchedule


def xi(tau: float, alpha_osc: float = 0.1) -> float:
    """Oscillation term: alpha * sin(2 pi tau) / (1 + exp((tau - 0.5) / 0.25))."""
    return alpha_osc * sin(2.0 * pi * tau) / (1.0 + exp((tau - 0.5) / 0.25))


class GammaController:
    """Stagnation feedback gamma from the best-so-far fitness, one update per iteration.

    Rules, first match wins:
      1. stall counter >= stall_window            -> 1.5
      2. delta > 0 and delta > 3 * mean of the non-zero deltas among the previous
         ``mean_window`` iterations (rule off if there are none)  -> 0.5
      3. otherwise                                -> 1.0
    """

    def __init__(self, stall_window: int = 5, mean_window: int = 10) -> None:
        self.stall_window = stall_window
        self._prev_best: float | None = None
        self._stall = 0
        self._deltas: deque[float] = deque(maxlen=mean_window)

    def update(self, best_fitness: float) -> float:
        if self._prev_best is None:
            self._prev_best = best_fitness
            return 1.0
        delta = self._prev_best - best_fitness
        self._prev_best = best_fitness
        self._stall = self._stall + 1 if delta == 0 else 0
        prev_nonzero = [d for d in self._deltas if d != 0]
        self._deltas.append(delta)  # history excludes the current delta when testing
        if self._stall >= self.stall_window:
            return 1.5
        if delta > 0 and prev_nonzero and delta > 3.0 * (sum(prev_nonzero) / len(prev_nonzero)):
            return 0.5
        return 1.0


class ABHHOEnergy(EnergySchedule):
    def __init__(self, alpha_osc: float = 0.1, use_gamma: bool = True) -> None:
        self.alpha_osc = alpha_osc
        self.use_gamma = use_gamma
        self.gamma = 1.0
        self._controller = GammaController()

    def observe(self, best_fitness: float) -> None:
        if self.use_gamma:
            self.gamma = self._controller.update(best_fitness)

    def energy(self, E0: float, tau: float) -> float:
        return 2.0 * E0 * ((1.0 - tau) + abs(xi(tau, self.alpha_osc)) * self.gamma)
