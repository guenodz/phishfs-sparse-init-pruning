"""Run a core on the benchmark functions and write results/sanity/<core>_benchmarks.csv.

Usage (from experiments/):
  python -m phishfs.sanity.run_sanity --config configs/sanity.yaml [--core hho|dbo|so|wo]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phishfs.config import EXPERIMENTS_DIR, load_config
from phishfs.fs import dbo, hho, so, wo
from phishfs.fs.agents import AgentPool
from phishfs.fs.framework import BudgetExhausted
from phishfs.sanity.benchmark_functions import FUNCTIONS, BenchmarkObjective

# HHO means at D = 30 from memory of Heidari et al. 2019, Table (D=30)
# -- VERIFY against the paper before citing.
HEIDARI_MEAN = {
    "F1": 3.95e-97,
    "F5": 1.32e-2,
    "F9": 0.0,
    "F10": 8.88e-16,
    "F11": 0.0,
    "F12": 2.08e-6,
}


# DBO means at D = 30 (Xue & Shen 2022): not filled in -- the paper's tables could
# not be accessed (paywalled); NaN until someone copies them from the paper (VERIFY).
XUE_MEAN = {name: float("nan") for name in HEIDARI_MEAN}

# SO means (Hashim & Hussien 2022): not filled in -- the paper's full text could
# not be accessed (ScienceDirect 403); NaN until copied from the paper (VERIFY).
HASHIM_MEAN = {name: float("nan") for name in HEIDARI_MEAN}

# WO means (Han et al. 2024): not filled in -- the paper's full text could not be
# accessed (ScienceDirect 403); NaN until copied from the paper (VERIFY).
HAN_MEAN = {name: float("nan") for name in HEIDARI_MEAN}


def _hho(obj, rng, pop):
    hho.optimize(obj, rng, pop)


def _dbo(obj, rng, pop):
    dbo.optimize(AgentPool(obj, rng, pop, obj.dim, obj.lb, obj.ub, "continuous"), rng)


def _so(obj, rng, pop):
    so.optimize(AgentPool(obj, rng, pop, obj.dim, obj.lb, obj.ub, "continuous"), rng)


def _wo(obj, rng, pop):
    wo.optimize(AgentPool(obj, rng, pop, obj.dim, obj.lb, obj.ub, "continuous"), rng)


# core -> (runner, reference column name, reference means)
CORES = {
    "hho": (_hho, "heidari_mean", HEIDARI_MEAN),
    "dbo": (_dbo, "xue_mean", XUE_MEAN),
    "so": (_so, "hashim_mean", HASHIM_MEAN),
    "wo": (_wo, "han_mean", HAN_MEAN),
}


def run_one(name: str, dim: int, pop: int, iters: int, seed: int, core: str = "hho") -> float:
    fn, lb, ub = FUNCTIONS[name]
    obj = BenchmarkObjective(fn, dim, lb, ub, iters)
    try:
        CORES[core][0](obj, np.random.default_rng(seed), pop)
    except BudgetExhausted:
        pass
    return obj.best


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--core", choices=sorted(CORES), default="hho")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    s = cfg["sanity"]
    _, ref_col, ref = CORES[args.core]

    rows = []
    for name in s["functions"]:
        best = [run_one(name, s["dim"], s["pop"], s["iters"], r, args.core)
                for r in range(s["runs"])]
        rows.append({"function": name, "mean": float(np.mean(best)),
                     "std": float(np.std(best)), ref_col: ref[name]})
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows, columns=["function", "mean", "std", ref_col])
    out = EXPERIMENTS_DIR / cfg["results_dir"] / "sanity" / f"{args.core}_benchmarks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    return df


if __name__ == "__main__":
    main()
