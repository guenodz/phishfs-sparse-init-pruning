"""Snake Optimizer (Hashim & Hussien 2022) written against ``AgentPool``.

Sources:
- Paper: F. A. Hashim, A. G. Hussien, "Snake Optimizer: A novel meta-heuristic
  optimization algorithm", Knowledge-Based Systems 242 (2022) 108320,
  doi:10.1016/j.knosys.2022.108320. The full text was not reachable (ScienceDirect
  403). Equations (1)-(20), their numbering and constants are taken from
  restatements: Abu Khurma, ..., Hashim et al., arXiv:2404.07216 (co-authored by
  the first SO author), Sec. 3.2; "New Evolutionary Selection Operators for Snake
  Optimizer", ECTA 2022 (scitepress 115243), Sec. 2 and Algorithm 1; and
  Mathematics 12(11) 1708 (2024), Sec. 2.
- Official code: ``SO.m`` of MathWorks File Exchange 106465 ("Snake Optimizer",
  A. Hussien, v1.0.0, 9 Feb 2022), whose equation comments use the same numbers.
  The zip needs a sign-in; the file was read from the copy in
  github.com/ihorizon2018/SO-CL (SO.m), identical to the File Exchange function
  except that it calls a local ``initialization`` (uniform, as Eq. (1)).
Where the restatements are ambiguous or disagree, the code is followed; every
paper-versus-code choice is listed at the end.

Notation: t iteration, T max iterations, t/T = tau = ``pool.progress``; X_food
the best snake, X_best,m / X_best,f the group bests, f fitness (minimised),
rand ~ U(0,1) drawn per dimension unless stated, eps = 2.22e-16 (MATLAB eps).

  Eq. (1)   X_i = X_min + rand (X_max - X_min)              (pool initialisation)
  Eqs. (2)-(3)  N_m = round(N/2) males (indices 0..N_m-1), N_f = N - N_m females.
  Eq. (4)   Temp = exp(-t/T)
  Eq. (5)   Q = c1 exp((t - T)/T), capped at 1;  c1 = 0.5
Exploration (Q < Threshold = 0.25), per dimension j with a new random snake
r of the same group and a new flag +-1 for every (i, j):
  Eq. (6)   X_i,m(t+1) = X_r,m(t) +- c2 A_m ((X_max - X_min) rand + X_min)
  Eq. (7)   A_m = exp(-f_r,m / f_i,m)                       c2 = 0.05
  Eq. (8)   X_i,f(t+1) = X_r,f(t) +- c2 A_f ((X_max - X_min) rand + X_min)
  Eq. (9)   A_f = exp(-f_r,f / f_i,f)
Exploitation, hot (Q >= 0.25 and Temp > Threshold2 = 0.6), one flag per snake:
  Eq. (10)  X_i(t+1) = X_food +- c3 Temp rand (X_food - X_i(t))     c3 = 2
Exploitation, cold (Temp <= 0.6): fight mode if rand > 0.6 (one draw per
iteration), else mating mode.
  Eq. (11)  X_i,m(t+1) = X_i,m(t) + c3 FM rand (Q X_best,f - X_i,m(t))
  Eq. (12)  X_i,f(t+1) = X_i,f(t) + c3 FF rand (Q X_best,m - X_i,f(t))
  Eq. (13)  FM = exp(-f_best,f / f_i)       Eq. (14)  FF = exp(-f_best,m / f_i)
  Eq. (15)  X_i,m(t+1) = X_i,m(t) + c3 M_m rand (Q X_i,f(t) - X_i,m(t))
  Eq. (16)  X_i,f(t+1) = X_i,f(t) + c3 M_f rand (Q X_i,m(t) - X_i,f(t))
  Eq. (17)  M_m = exp(-f_i,f / f_i,m)       Eq. (18)  M_f = exp(-f_i,m / f_i,f)
  Egg hatches with probability 0.5 (egg = +-1, hatch if +1); then the worst
  male's and worst female's candidates are replaced:
  Eqs. (19)-(20)  X_worst = X_min + rand (X_max - X_min)  (one scalar rand)
Selection (code): every candidate is evaluated and replaces its snake only if
strictly better; then X_best,m / X_best,f are replaced if the group's best
improves strictly, and X_food is the better of the two (female on ties).

Pool mapping. Snake i is pool agent i (males first). ``pool.X`` / ``pool.fit``
(and masks) are the snakes' positions and fitnesses. All candidates of an
iteration are generated from a snapshot taken after ``tick()`` (the code
generates Xnewm/Xnewf before evaluating any of them), then evaluated in index
order (males, then females) with ``try_move`` and accepted iff strictly better,
otherwise rejected. The egg-hatch replacement is such a candidate: evaluated,
counted, and kept only if better, exactly as in the code. Core-side state:
X_best,m, f_best,m, X_best,f, f_best,f (the code's group bests), refreshed at the
start of every iteration after the first from the pool with the code's strict
rule; this is where the code refreshes them (end of the previous iteration),
and it also picks up an E3 pruning of the incumbent done in
``end_iteration``. E3 (``_e``) changes masks, never positions. E3'
(Amendment A, ``_e23``) also writes the pruning back into the agent's position;
``end_iteration`` then reports old_x -> new_x and a stored group best equal to
old_x is replaced by new_x with the pruned fitness at once, so no group best
refers to a position the pool no longer holds.

Paper versus code (choice in brackets):
1. Eqs. (11)-(12): two restatements write the fight target as X_best (no Q)
   and use +-; the code (and Mathematics 12 1708) uses Q X_best with +. [code]
2. Eqs. (11)-(12), (15)-(16): restatements write +- (diversity flag); the code
   applies the flag only in Eqs. (6), (8), (10). [code]
3. Egg hatching: the ECTA Algorithm 1 lists the worst-snake replacement after
   every mating step; the code hatches with probability 0.5. [code]
4. Eqs. (19)-(20): the code's ``lb + rand*(ub-lb)`` uses one scalar rand, so
   all coordinates of the new snake are equal. [code]
5. Greedy selection is not stated in the restatements; the code replaces a
   snake only by a strictly better candidate (also for Eqs. (19)-(20)). [code]
6. Schedules: the code uses t = 1..T in Eqs. (4)-(5); here t/T = tau, which on
   benchmarks is (t-1)/T (a 1/T offset) and is evaluation-based in FS.
   Q = 0.5 exp(tau - 1) lies in [0.18, 0.5]: exploration while tau < 1 + ln 0.5
   (0.307), hot while tau < -ln 0.6 (0.511), cold afterwards.
7. Odd N: the code's mating loop reads X_f(i) for i up to N_m > N_f (an index
   error in MATLAB). Here male i mates with female i mod N_f. Only odd N.
8. Initial X_food: the code takes the population's argmin (male on ties);
   here the group-best rule (female on ties) is used from the first iteration.
   They differ only on an exact tie between the two group bests.
9. Unmoved candidates (clipped back onto the snake's own position) spend no
   evaluation, as in the phase-1 optimizers.
"""
from __future__ import annotations

import numpy as np

THRESHOLD = 0.25    # Q < Threshold: exploration (no food)
THRESHOLD2 = 0.6    # Temp > Threshold2: hot (move to food); else cold
C1 = 0.5            # Eq. (5)
C2 = 0.05           # Eqs. (6), (8)
C3 = 2.0            # Eqs. (10)-(12), (15)-(16)
FIGHT_RAND = 0.6    # cold: fight mode if rand > 0.6, else mating mode
P_EGG = 0.5         # egg = vec_flag(floor(2 rand + 1)) == 1
EPS = float(np.finfo(float).eps)  # MATLAB eps in the fitness ratios


def groups(n: int) -> tuple[range, range]:
    """Eqs. (2)-(3): males 0..round(n/2)-1 (MATLAB round), females the rest."""
    nm = (n + 1) // 2
    return range(0, nm), range(nm, n)


def temperature(tau: float) -> float:
    """Eq. (4) Temp = exp(-t/T)."""
    return float(np.exp(-tau))


def food_quantity(tau: float) -> float:
    """Eq. (5) Q = c1 exp((t - T)/T), capped at 1."""
    return min(C1 * float(np.exp(tau - 1.0)), 1.0)


def phase(tau: float, u: float) -> str:
    """Phase at progress tau; u is the cold-phase fight/mating draw."""
    if food_quantity(tau) < THRESHOLD:
        return "explore"
    if temperature(tau) > THRESHOLD2:
        return "hot"
    return "fight" if u > FIGHT_RAND else "mate"


def hatch(lb: float, ub: float, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Eqs. (19)-(20) as coded: lb + rand (ub - lb) with one scalar rand."""
    return np.full(dim, lb + rng.random() * (ub - lb))


def _flags(shape, rng: np.random.Generator) -> np.ndarray:
    """vec_flag(floor(2 rand + 1)): +1 if rand < 0.5 else -1."""
    return np.where(rng.random(shape) < 0.5, 1.0, -1.0)


def _food(xbest_m, fbest_m, xbest_f, fbest_f):
    """X_food: the better group best (female on ties, as in the code)."""
    return (xbest_m, fbest_m) if fbest_m < fbest_f else (xbest_f, fbest_f)


def _explore(Xg: np.ndarray, fg: np.ndarray, lb: float, ub: float,
             rng: np.random.Generator) -> np.ndarray:
    """Eqs. (6)-(9) for one group: new leader and flag for every (i, j)."""
    n, D = Xg.shape
    lead = rng.integers(n, size=(n, D))
    A = np.exp(-fg[lead] / (fg[:, None] + EPS))
    step = (ub - lb) * rng.random((n, D)) + lb
    return Xg[lead, np.arange(D)] + _flags((n, D), rng) * C2 * A * step


def optimize(pool, rng: np.random.Generator) -> None:
    """Run SO on ``pool`` until the objective raises BudgetExhausted."""
    lb, ub, D, N = pool.lb, pool.ub, pool.dim, pool.pop_size
    males, females = groups(N)
    nm, nf = len(males), len(females)

    def group_best(idx: range) -> tuple[np.ndarray, float]:
        fit = pool.fit[idx.start:idx.stop]
        k = int(np.argmin(fit))
        return pool.X[idx.start + k].copy(), float(fit[k])

    xbest_m, fbest_m = group_best(males)
    xbest_f, fbest_f = group_best(females)

    def step(i: int, new: np.ndarray) -> None:
        f = pool.try_move(i, new)
        if f < pool.fit[i]:
            pool.accept(i)
        else:
            pool.reject(i)

    it = 0
    while True:
        pool.tick()
        X, fit = pool.X.copy(), pool.fit.copy()
        if it > 0:  # the code's end-of-iteration group-best update (strict)
            x, f = group_best(males)
            if f < fbest_m:
                xbest_m, fbest_m = x, f
            x, f = group_best(females)
            if f < fbest_f:
                xbest_f, fbest_f = x, f
        xfood, _ = _food(xbest_m, fbest_m, xbest_f, fbest_f)

        tau = pool.progress
        temp, q = temperature(tau), food_quantity(tau)
        Xm, Xf = X[:nm], X[nm:]
        fm, ff = fit[:nm], fit[nm:]
        ph = phase(tau, 0.0)
        if ph == "mate":  # cold: the code draws rand > 0.6 for fight vs mating
            ph = phase(tau, rng.random())

        if ph == "explore":                                   # Eqs. (6)-(9)
            new_m = _explore(Xm, fm, lb, ub, rng)
            new_f = _explore(Xf, ff, lb, ub, rng)
        elif ph == "hot":                                     # Eq. (10)
            new_m = xfood + C3 * _flags((nm, 1), rng) * temp \
                * rng.random((nm, D)) * (xfood - Xm)
            new_f = xfood + C3 * _flags((nf, 1), rng) * temp \
                * rng.random((nf, D)) * (xfood - Xf)
        elif ph == "fight":                                   # Eqs. (11)-(14)
            FM = np.exp(-fbest_f / (fm + EPS))[:, None]
            FF = np.exp(-fbest_m / (ff + EPS))[:, None]
            new_m = Xm + C3 * FM * rng.random((nm, D)) * (q * xbest_f - Xm)
            new_f = Xf + C3 * FF * rng.random((nf, D)) * (q * xbest_m - Xf)
        else:                                                 # Eqs. (15)-(20)
            pair = np.arange(nm) % nf          # male i mates with female i mod N_f
            Mm = np.exp(-ff[pair] / (fm + EPS))[:, None]
            Mf = np.exp(-fm[:nf] / (ff + EPS))[:, None]
            new_m = Xm + C3 * rng.random((nm, D)) * Mm * (q * Xf[pair] - Xm)
            new_f = Xf + C3 * rng.random((nf, D)) * Mf * (q * Xm[:nf] - Xf)
            if rng.random() < P_EGG:                          # egg hatches
                new_m[int(np.argmax(fm))] = hatch(lb, ub, D, rng)  # Eq. (19)
                new_f[int(np.argmax(ff))] = hatch(lb, ub, D, rng)  # Eq. (20)

        for k in range(nm):
            step(males[k], np.clip(new_m[k], lb, ub))
        for k in range(nf):
            step(females[k], np.clip(new_f[k], lb, ub))

        ev = pool.end_iteration(it)
        if ev is not None:  # E3' write-back (plain mode): refresh stored group bests
            if np.array_equal(xbest_m, ev.old_x):
                xbest_m, fbest_m = ev.new_x.copy(), ev.new_f
            if np.array_equal(xbest_f, ev.old_x):
                xbest_f, fbest_f = ev.new_x.copy(), ev.new_f
        it += 1
