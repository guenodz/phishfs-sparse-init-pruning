"""Dung Beetle Optimizer (Xue & Shen 2022) written against ``AgentPool``.

Source: J. Xue, B. Shen, "Dung beetle optimizer: a new meta-heuristic algorithm
for global optimization", J. Supercomputing 79 (2023) 7305-7336,
doi:10.1007/s11227-022-04959-6; and the authors' MATLAB demo ``DBO.m``
("Programmed by Jian-kai Xue, Updated 28 Nov. 2022"), File Exchange 121318,
byte-identical copies in github.com/Lancephil/Dung-Beetle-Optimizer
(Matlab/DBO.m) and two other repositories. Where the paper is ambiguous the code
is followed; every paper-versus-code choice is listed at the end.

Notation: t iteration, x_i(t) agent i, R = 1 - t/T_max (here R = 1 - tau with
tau = ``pool.progress``, read where the code computes R, i.e. after the rolling
phase). Population roles in paper order (N = 30: 6 / 6 / 7 / 11).

Rolling beetles (no obstacle, probability 0.9):
  Eq. (1)  x_i(t+1) = x_i(t) + alpha * k * x_i(t-1) + b * |x_i(t) - X^w|
           k = 0.1 (deflection), b = 0.3, alpha = 1 if rand > lambda else -1
           (lambda = 0.1), X^w the worst position.
Rolling beetles (obstacle, dance, probability 0.1):
  Eq. (2)  x_i(t+1) = x_i(t) + tan(theta) * |x_i(t) - x_i(t-1)|,
           theta in (0, pi]; no update when theta = pi/2 or pi.
Brood balls:
  Eq. (3)  Lb* = max(X* (1 - R), Lb),  Ub* = min(X* (1 + R), Ub)
           X* the current local best.
  Eq. (4)  B_i(t+1) = X* + b1 (B_i(t) - Lb*) + b2 (B_i(t) - Ub*),
           b1, b2 ~ U(0,1)^D; result bounded to [Lb*, Ub*].
Small (foraging) beetles:
  Eq. (5)  Lb^b = max(X^b (1 - R), Lb),  Ub^b = min(X^b (1 + R), Ub)
           X^b the global best.
  Eq. (6)  x_i(t+1) = x_i(t) + C1 (x_i(t) - Lb^b) + C2 (x_i(t) - Ub^b),
           C1 ~ N(0,1) (scalar), C2 ~ U(0,1)^D.
Thieves:
  Eq. (7)  x_i(t+1) = X^b + S * g * (|x_i(t) - X*| + |x_i(t) - X^b|),
           S = 0.5, g ~ N(0,1)^D.
Selection: every agent keeps a personal best (pX, pFit) replaced only by a
strictly better candidate; X^b is the best personal best.

Pool mapping. ``pool.X`` / ``pool.fit`` (and masks) are the personal bests
pX / pFit. Each candidate is evaluated with ``try_move`` and accepted when
strictly better than the stored fitness, otherwise rejected. Core-side copies:
``x``/``fx`` (the MATLAB arrays x/fit: last candidate of every agent and its
fitness; X^w and X* are taken from these), ``pX`` (personal bests at the start
of the iteration: the code reads pX, not updated ones, for the whole iteration
and updates pX only at its end; accepting immediately is equivalent because an
agent's update reads only its own pX row plus X^b, X*, X^w) and ``prev``
(x_i(t-1) = the code's XX = personal bests at the start of the previous
iteration; initially the initial positions, as XX = pX in the code).

Paper versus code (choice in brackets):
1. x_i(t) and x_i(t-1) in Eqs. (1), (2), (4), (6), (7): the code uses the
   personal best pX and the previous iteration's pX (XX). [code]
2. X^w: the code takes the worst of the current candidate array x by fit,
   computed at the start of the iteration. [code]
3. X*: the code takes the best of the candidate array after the rolling phase
   (new rolling candidates, other agents' previous candidates). [code]
4. Obstacle draw: Algorithm 1 draws it per rolling beetle; the code draws one
   r2 per iteration shared by all rolling beetles. [paper: per beetle]
5. theta: the paper gives theta in (0, pi]; the code draws an integer degree
   uniformly from 1..180. The code's "no update" branch for 90/180 degrees is
   overwritten by the following line (tan(pi/2) ~ 1.6e16, then clipped). [code
   distribution; paper rule: no update at 90 and 180 degrees, which spends no
   evaluation since the position is unchanged]
6. Role counts: the paper and code fix 6/6/7/11 for N = 30 (code: rolling =
   round(0.2 N), brood up to index 12, small 13..19, thieves 20..N). For other N
   the cumulative boundaries 6/30, 12/30, 19/30 of N are rounded half up
   (MATLAB round); N = 20 gives 4/4/5/7. [proportions]
7. Eq. (4) bounding: the code applies Bounds(x, Lb*, Ub*), lower then upper,
   so Ub* wins where Lb* > Ub* (negative X*); reproduced by ``bounds``. Eqs.
   (1), (2), (6), (7) are bounded to [Lb, Ub] as in the code.
8. R: the code uses R = 1 - t/M with t = 1..M; here R = 1 - tau (evaluation-
   based in FS, (t-1)/M on benchmarks).
9. Unmoved candidates (theta = 90/180 degrees, or a step clipped back onto
   the personal best) spend no evaluation, as in the phase-1 optimizers.

E3' write-back (Amendment A, ``_e23``): when ``end_iteration`` reports that the
pruned agent's position moved from old_x to new_x, its rows of ``x`` and
``prev`` that still hold old_x are set to new_x (and ``fx`` to the pruned
fitness). Other agents' rows are their own and are left alone; X^b, X* and X^w
are recomputed every iteration.
"""
from __future__ import annotations

from math import pi

import numpy as np

K = 0.1                     # Eq. (1) deflection coefficient k
B = 0.3                     # Eq. (1) constant b
S = 0.5                     # Eq. (7) constant S
LAMBDA = 0.1                # Eq. (1) alpha = 1 if rand > lambda else -1
P_ROLL_NO_OBSTACLE = 0.9    # Algorithm 1: Eq. (1) with prob. 0.9, else Eq. (2)
ROLE_COUNTS_N30 = (6, 6, 7, 11)  # rolling, brood, small, thief at N = 30
_CUM_N30 = (6, 12, 19)


def _round_half_up(num: int, den: int) -> int:
    """round(num / den) half away from zero for non-negative integers (MATLAB)."""
    return (2 * num + den) // (2 * den)


def role_ranges(n: int) -> tuple[range, range, range, range]:
    """Index ranges of the rolling, brood, small and thief beetles."""
    e1, e2, e3 = (_round_half_up(n * c, 30) for c in _CUM_N30)
    return range(0, e1), range(e1, e2), range(e2, e3), range(e3, n)


def bounds(x: np.ndarray, lo, hi) -> np.ndarray:
    """MATLAB ``Bounds``: apply the lower bound, then the upper bound."""
    return np.minimum(np.maximum(x, lo), hi)


def optimize(pool, rng: np.random.Generator) -> None:
    """Run DBO on ``pool`` until the objective raises BudgetExhausted."""
    lb, ub, D = pool.lb, pool.ub, pool.dim
    rolling, brood, small, thief = role_ranges(pool.pop_size)
    x = pool.X.copy()      # MATLAB x: last candidate of each agent
    fx = pool.fit.copy()   # MATLAB fit
    prev = pool.X.copy()   # MATLAB XX: x_i(t-1)

    def step(i: int, new: np.ndarray) -> None:
        f = pool.try_move(i, new)
        x[i], fx[i] = new, f
        if f < pool.fit[i]:
            pool.accept(i)
        else:
            pool.reject(i)

    it = 0
    while True:
        pool.tick()
        pX = pool.X.copy()
        gbest = pX[pool.best()[0]].copy()        # X^b
        worst = x[int(np.argmax(fx))].copy()     # X^w

        for i in rolling:
            if rng.random() < P_ROLL_NO_OBSTACLE:
                alpha = 1.0 if rng.random() > LAMBDA else -1.0
                new = pX[i] + B * np.abs(pX[i] - worst) + alpha * K * prev[i]  # Eq. (1)
            else:
                deg = int(rng.integers(1, 181))
                if deg in (90, 180):
                    new = pX[i].copy()
                else:
                    new = pX[i] + np.tan(deg * pi / 180) * np.abs(pX[i] - prev[i])  # Eq. (2)
            step(i, bounds(new, lb, ub))

        local = x[int(np.argmin(fx))].copy()      # X*
        R = 1.0 - pool.progress
        lb_s = bounds(local * (1 - R), lb, ub)    # Eq. (3)
        ub_s = bounds(local * (1 + R), lb, ub)
        lb_b = bounds(gbest * (1 - R), lb, ub)    # Eq. (5)
        ub_b = bounds(gbest * (1 + R), lb, ub)

        for i in brood:                            # Eq. (4)
            new = local + rng.random(D) * (pX[i] - lb_s) + rng.random(D) * (pX[i] - ub_s)
            step(i, bounds(new, lb_s, ub_s))
        for i in small:                            # Eq. (6)
            new = pX[i] + rng.standard_normal() * (pX[i] - lb_b) \
                + rng.random(D) * (pX[i] - ub_b)
            step(i, bounds(new, lb, ub))
        for i in thief:                            # Eq. (7)
            new = gbest + S * rng.standard_normal(D) * (
                np.abs(pX[i] - local) + np.abs(pX[i] - gbest))
            step(i, bounds(new, lb, ub))

        prev = pX
        ev = pool.end_iteration(it)
        if ev is not None:  # E3' write-back (plain mode): refresh the agent's copies
            i = ev.idx
            if np.array_equal(x[i], ev.old_x):
                x[i], fx[i] = ev.new_x, ev.new_f
            if np.array_equal(prev[i], ev.old_x):
                prev[i] = ev.new_x
        it += 1
