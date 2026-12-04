"""Walrus Optimizer (Han et al. 2024) written against ``AgentPool``.

Sources:
- Paper: M. Han, Z. Du, K. F. Yuen, H. Zhu, Y. Li, Q. Yuan, "Walrus optimizer: A
  novel nature-inspired metaheuristic algorithm", Expert Systems with Applications
  239 (2024) 122413, doi:10.1016/j.eswa.2023.122413. The full text was not
  reachable (ScienceDirect 403). The equations below use the numbering of the
  open-access restatement in Geng, Li & Deng, "An Improved Binary Walrus Optimizer
  ...", Biomimetics 9(8) 501 (2024), Sec. 3 (https://www.mdpi.com/2313-7673/9/8/501),
  cross-checked with "A Binary Walrus Optimizer for Feature Selection Problem",
  Computación y Sistemas 29(2) (2025) (scielo S1405-55462025000200955). These are
  NOT the original paper's equation numbers.
- Official code: ``WO.m``, ``hal.m``, ``levyFlight.m`` of MathWorks File Exchange
  154702 ("Walrus Optimizer (WO)", Q. Yuan, v1.0.0, 7 Nov 2023; header "Source codes
  demo version 1.0, programming: Muxuan Han & Qiuyu Yuan"). The zip needs a
  sign-in; three GitHub copies with the authors' header were read and agree:
  NiiAmu28/Feed-Foward-Neural-Network (WO/WO.m, hal.m, levyFlight.m) and
  thebalanceder/chekml (.../WalrusOptimizer_re/) are identical up to whitespace;
  yst1230/Parameter-estimation-method-for-neural-mass-models (WO2024.m) differs
  only by a ``parfor`` evaluation loop.
The restatements give no constants or branch thresholds; those come from the code.
Where the restatements and the code disagree, the code's equations are followed,
except for two state defects of the code (items 1-2 below). Every choice is listed
at the end.

Notation: t iteration, T max iterations, t/T = tau = ``pool.progress``; X_best,
X_second the best and second-best positions found so far (core-side memory); r_k
~ U(0,1); f fitness (minimised).

  Eq. (1)   X = LB + rand (UB - LB)                         (pool initialisation)
  Eq. (6)   alpha = 1 - t/T          Eq. (5)  A = 2 alpha
  Eq. (7)   R = 2 r1 - 1             Eq. (4)  DangerSignal = A R
  Eq. (8)   SafetySignal = r2        (r1, r2: one scalar each per iteration)
  Eq. (11)  beta = 1 - 1/(1 + exp((T/2 - t)/T * 10))
Migration, |DangerSignal| >= 1 (exploration), whole herd at once:
  Eqs. (9)-(10)  X(t+1) = X(t) + beta r3^2 (X_m - X_n), with X_m, X_n the rows of
            two independent random permutations of the herd; one scalar r3.
Roosting, |DangerSignal| < 1 and SafetySignal >= 0.5 (reproduction).
Population: N_f = round(0.4 N) females, N_m = N_f males, N_c = N - 2 N_f
juveniles; indices males, females, juveniles (code order).
  Males (Halton): male k (k = 1..N_m) -> LB + hal(k, 7) (UB - LB), hal the base-7
            radical inverse (1-D Halton); one scalar per male, so all coordinates
            are equal and the point is the same at every roosting step.
  Eq. (12)  Female_k(t+1) = Female_k + alpha (Male_k(t+1) - Female_k)
                            + (1 - alpha)(X_best - Female_k)
  Eq. (13)  Juvenile(t+1) = P (O - Juvenile),  P = rand (one per juvenile)
  Eq. (14)  O = X_best + Juvenile .* LF
  Eqs. (15)-(16) LF = Levy: u / |v|^(1/1.5), u ~ N(0, sigma^2), v ~ N(0, 1),
            sigma = Mantegna's sigma for beta = 1.5 (0.6966).
Foraging, |DangerSignal| < 1 and SafetySignal < 0.5:
  Eq. (17)  fleeing, |DangerSignal| >= 0.5: X_i(t+1) = X_i R - |X_best - X_i| r4^2,
            r4 one scalar per walrus, R the same draw as in Eq. (7).
  Eqs. (18)-(21) gathering, |DangerSignal| < 0.5, per (i, j):
            X1 = X_best,j - a1 b1 |X_best,j - X_ij|,
            X2 = X_second,j - a2 b2 |X_second,j - X_ij|,  X_ij(t+1) = (X1 + X2)/2,
            a = beta rand - beta, b = tan(theta pi), theta = rand.
Selection (code): none. Every walrus takes its new position; positions are
clipped to [LB, UB] and evaluated at the start of the next iteration, where
X_best / X_second are updated in index order: f < f_best -> X_best;
f_best < f < f_second -> X_second (an improved best is not demoted to second).

Pool mapping. Walrus i is pool agent i. Every update is unconditional:
``pool.move`` for every agent, in index order. The new positions of an iteration
are generated from a snapshot of ``pool.X`` taken after ``tick()`` (the code
updates whole groups at once; female k reads male k's new Halton point, as the
code's in-place update does). Core-side state: ``Memory`` (X_best, f_best,
X_second, f_second), all-time, starting at zeros / inf as in the code. It is
updated at the start of every iteration from the pool's current positions and
fitnesses (index order), which is where the code evaluates; this also picks up an
E3 pruning of the incumbent done in ``end_iteration`` (E3 changes masks, never
positions). Under E3' (Amendment A, ``_e23``) the pruning is also written back
into the position; ``end_iteration`` reports old_x -> new_x and
``Memory.replace`` swaps a stored Best/Second equal to old_x for new_x with the
pruned fitness. The code's last update after its final evaluation is never
evaluated, so nothing is lost when the budget ends.

Paper versus code (choice in brackets):
1. Leader in Eqs. (12), (14), (17): the paper (both restatements) uses X_best,
   "the leader walrus". The code uses ``GBestX = repmat(Best_Pos, N, 1)``, set
   once before the loop while Best_Pos is still zeros and never refreshed, so it
   pulls towards the origin. This is a state defect of the code (its own name
   says global best), so X_best = Best_Pos (current memory) is used. [paper]
2. Eq. (12) partner: the paper pairs female k with a male. The code's female loop
   reads ``X(i,:)`` with ``i`` left over from the male loop (always the last male).
   Same kind of defect; female k uses male k (N_m = N_f). [paper]
3. Population: the restatements give 45 % males, 45 % females, 10 % juveniles;
   the code uses P = 0.4 (``F_number = round(0.4 N)``), i.e. 40/40/20. [code]
4. Levy flight: the restatements have LF = 0.05 x / |y|^(1/beta); the code's
   ``levyFlight`` has no 0.05 factor. [code]
5. Migration: restatements write r3^2 ("r32" in the extraction); the code uses
   r3^2 and random permutations for X_m, X_n. Fleeing: restatements' extraction
   reads "r42" (r4^2 or r4/2); the code uses r4^2. [code]
6. Halton: the restatements give no formula; the code uses the 1-D base-7
   radical inverse of the male's index (deterministic). Implemented directly as
   ``halton``; no randomness, so the run's rng drives every other draw. [code]
7. Thresholds |DangerSignal| >= 1 (migration), SafetySignal >= 0.5 (roosting),
   |DangerSignal| >= 0.5 (fleeing) are not stated in the restatements' equations;
   from the code (and the Biomimetics flowchart). [code]
8. Schedules: the code uses t = 0..T-1 in alpha and beta; here t/T = tau, which
   on benchmarks is the same t/T (the pool's initial evaluation is the code's
   first evaluation) and is evaluation-based in FS.
9. Unmoved candidates (clipped onto the walrus's own position, e.g. a male
   re-placed on its Halton point) spend no evaluation and keep their fitness,
   as in the phase-1 optimizers; the code re-evaluates them.
10. MATLAB ``round`` (half away from zero) is used for N_f.
"""
from __future__ import annotations

import math

import numpy as np

P_FEMALE = 0.4        # proportion of females (code); males = females
HALTON_BASE = 7       # hal(i, 7) for the male positions (code)
LEVY_BETA = 1.5       # levyFlight beta (code); Eq. (16) epsilon = 1.5
DANGER_MIGRATE = 1.0  # |DangerSignal| >= 1: migration
SAFETY_ROOST = 0.5    # SafetySignal >= 0.5: roosting (reproduction)
DANGER_FLEE = 0.5     # foraging: |DangerSignal| >= 0.5 fleeing, else gathering
BETA_SLOPE = 10.0     # Eq. (11)


def groups(n: int) -> tuple[range, range, range]:
    """Males, females, juveniles: N_f = round(0.4 N) (MATLAB round), N_m = N_f."""
    nf = int(math.floor(P_FEMALE * n + 0.5))
    nm = nf
    return range(0, nm), range(nm, nm + nf), range(nm + nf, n)


def halton(index: int, base: int) -> float:
    """``hal.m``: radical inverse of ``index`` in ``base`` (1-D Halton point)."""
    result, f, i = 0.0, 1.0 / base, index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def alpha(tau: float) -> float:
    """Eq. (6) alpha = 1 - t/T."""
    return 1.0 - tau


def beta(tau: float) -> float:
    """Eq. (11) beta = 1 - 1/(1 + exp((T/2 - t)/T * 10))."""
    return 1.0 - 1.0 / (1.0 + math.exp((0.5 - tau) * BETA_SLOPE))


def phase(danger: float, safety: float) -> str:
    """Branch of the code: migrate / roost / flee / gather."""
    if abs(danger) >= DANGER_MIGRATE:
        return "migrate"
    if safety >= SAFETY_ROOST:
        return "roost"
    return "flee" if abs(danger) >= DANGER_FLEE else "gather"


def levy_sigma(b: float = LEVY_BETA) -> float:
    return (math.gamma(1 + b) * math.sin(math.pi * b / 2)
            / (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)


def levy(d: int, rng: np.random.Generator) -> np.ndarray:
    """``levyFlight(d)``: u / |v|^(1/beta), u ~ N(0, sigma^2), v ~ N(0, 1)."""
    u = rng.standard_normal(d) * levy_sigma()
    v = rng.standard_normal(d)
    return u / np.abs(v) ** (1 / LEVY_BETA)


class Memory:
    """The code's Best_Pos/Best_Score and Second_Pos/Second_Score (all-time)."""

    def __init__(self, dim: int):
        self.best_x, self.best_f = np.zeros(dim), np.inf
        self.second_x, self.second_f = np.zeros(dim), np.inf

    def update(self, X: np.ndarray, fit: np.ndarray) -> None:
        for x, f in zip(X, fit):
            f = float(f)
            if f < self.best_f:
                self.best_f, self.best_x = f, np.array(x, dtype=float)
            if self.best_f < f < self.second_f:
                self.second_f, self.second_x = f, np.array(x, dtype=float)

    def replace(self, old_x: np.ndarray, new_x: np.ndarray, new_f: float) -> None:
        """E3' write-back (Amendment A): a stored position equal to the pruned
        agent's old position becomes the new one, with the pruned fitness; Best
        and Second are swapped if that made Second the better one."""
        if np.array_equal(self.best_x, old_x):
            self.best_x, self.best_f = np.array(new_x, dtype=float), float(new_f)
        if np.array_equal(self.second_x, old_x):
            self.second_x, self.second_f = np.array(new_x, dtype=float), float(new_f)
        if self.second_f < self.best_f:
            self.best_x, self.second_x = self.second_x, self.best_x
            self.best_f, self.second_f = self.second_f, self.best_f


def migrate(X: np.ndarray, b: float, rng: np.random.Generator) -> np.ndarray:
    """Eqs. (9)-(10): X + beta r3^2 (X[perm1] - X[perm2]), one scalar r3."""
    r3 = rng.random()
    n = X.shape[0]
    return X + (b * r3 ** 2) * (X[rng.permutation(n)] - X[rng.permutation(n)])


def roost(X: np.ndarray, best: np.ndarray, a: float, lb: float, ub: float,
          rng: np.random.Generator) -> np.ndarray:
    """Roosting: males to Halton points, Eq. (12) females, Eqs. (13)-(16) juveniles."""
    n, D = X.shape
    males, females, juveniles = groups(n)
    new = X.copy()
    for k, i in enumerate(males):
        new[i] = lb + halton(k + 1, HALTON_BASE) * (ub - lb)
    for k, j in enumerate(females):
        new[j] = X[j] + a * (new[males[k]] - X[j]) + (1 - a) * (best - X[j])
    for i in juveniles:
        p = rng.random()
        o = best + X[i] * levy(D, rng)
        new[i] = p * (o - X[i])
    return new


def flee(X: np.ndarray, best: np.ndarray, R: float,
         rng: np.random.Generator) -> np.ndarray:
    """Eq. (17): X R - |X_best - X| r4^2, one r4 per walrus."""
    r4 = rng.random(X.shape[0])[:, None]
    return X * R - np.abs(best - X) * r4 ** 2


def gather(X: np.ndarray, best: np.ndarray, second: np.ndarray, b: float,
           rng: np.random.Generator) -> np.ndarray:
    """Eqs. (18)-(21), drawn per (i, j)."""
    theta1, r1, theta2, r2 = rng.random((4,) + X.shape)
    a1, a2 = b * r1 - b, b * r2 - b
    x1 = best - a1 * np.tan(theta1 * np.pi) * np.abs(best - X)
    x2 = second - a2 * np.tan(theta2 * np.pi) * np.abs(second - X)
    return (x1 + x2) / 2


def optimize(pool, rng: np.random.Generator) -> None:
    """Run WO on ``pool`` until the objective raises BudgetExhausted."""
    lb, ub, N = pool.lb, pool.ub, pool.pop_size
    mem = Memory(pool.dim)

    it = 0
    while True:
        pool.tick()
        X = pool.X.copy()
        mem.update(X, pool.fit.copy())      # the code's evaluation-time update

        tau = pool.progress
        a, b = alpha(tau), beta(tau)
        R = 2 * rng.random() - 1            # Eq. (7)
        danger = 2 * a * R                  # Eqs. (4)-(5)
        safety = rng.random()               # Eq. (8)

        ph = phase(danger, safety)
        if ph == "migrate":
            new = migrate(X, b, rng)
        elif ph == "roost":
            new = roost(X, mem.best_x, a, lb, ub, rng)
        elif ph == "flee":
            new = flee(X, mem.best_x, R, rng)
        else:
            new = gather(X, mem.best_x, mem.second_x, b, rng)

        for i in range(N):
            pool.move(i, np.clip(new[i], lb, ub))

        ev = pool.end_iteration(it)
        if ev is not None:  # E3' write-back (plain mode)
            mem.replace(ev.old_x, ev.new_x, ev.new_f)
        it += 1
