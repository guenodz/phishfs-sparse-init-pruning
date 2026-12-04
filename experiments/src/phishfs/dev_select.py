"""The pre-registered development selection rule (spec 6, rule_version 2).

    uv run python -m phishfs.dev_select --results results_dev --config configs/dev.yaml [--out F]

Chooses the proposed method's core, variant (E1+E2+E3 = ``e`` or E2+E3 = ``e23``), rho and s from
the 24 grid configurations, on the development datasets only, by this mechanical rule (decided
before any development result existed; it must not be edited afterwards):

1. Only XGB rows at the config's alpha are used. Reference baselines are the main_methods that are
   not grid configurations (ga, bhho, bpso and the three plain cores). On every dataset the best
   baseline is the one with the highest mean MCC (ties: first in config order).
2. A configuration is eligible on a dataset iff its mean MCC >= best baseline mean - 0.005 AND NOT
   (two-sided Wilcoxon p < 0.05 paired by run against that baseline AND the configuration is
   worse, i.e. ``signed_rank_sign(config - baseline) < 0``; the analysis uses the same sign
   convention). Pairs with a NaN are dropped. It is eligible overall iff eligible on every dataset.
3. Per dataset the overall-eligible configurations are ranked by mean ``n_selected`` ascending
   (average ranks for ties); the score is the mean rank over datasets; the lowest score wins.
4. Score ties: smaller s, then smaller rho, then ``e23`` before ``e``, then the core name.

Exit codes: 0 chosen; 3 no configuration is eligible (``chosen`` is null in the output);
2 refused, nothing is selected and nothing is written: the results are incomplete (a
configuration or baseline missing on a dataset, or any of runs run_offset+1..run_offset+R
missing), or main_methods is not exactly the 24 pre-registered grid ids plus the 6 reference baselines, or the records are
unpaired (differing test_idx_hash within a (dataset, run)), or any lacks git_hash, config_hash
or git_dirty, or they mix (git_hash, config_hash)
combinations, or any was produced from a dirty working tree. selection.json records the
provenance summary of the records it was computed from.

Numeric notes: the margin is compared with a 1e-12 tolerance so that a difference of exactly
0.005 is not decided by float rounding; a configuration whose MCC is NaN in every run is
ineligible, a baseline with no valid MCC is an error; a NaN mean n_selected ranks last.
"""
# Import order matters: phishfs (lightgbm -> xgboost -> torch) must come first.
import phishfs  # noqa: F401  isort: skip

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from phishfs.analysis.compare import signed_rank_sign
from phishfs.analysis.load import check_pairing, load_runs, provenance_summary
from phishfs.analysis.stats import wilcoxon_paired
from phishfs.config import load_config
from phishfs.methods import CORES, MethodSpec, format_method, parse_method

RULE_VERSION = 2
MARGIN = 0.005
P_THRESHOLD = 0.05
CLASSIFIER = "xgb"
_EPS = 1e-12
_VARIANTS = ("e", "e23")
GRID_VALUES = (0.10, 0.25)  # rho and s grids (spec 6)
REFERENCE_BASELINES = frozenset({"ga", "bhho", "bpso", "dbo_plain", "so_plain", "wo_plain"})
PRE_REGISTERED_GRID = frozenset(format_method(MethodSpec(f"{c}_{v}", r, s)) for c in CORES
                                for v in _VARIANTS for r in GRID_VALUES for s in GRID_VALUES)


class IncompleteResults(ValueError):
    """The results do not cover every configuration, baseline and run: never select on them."""


class InvalidMethodLists(ValueError):
    """main_methods is not the pre-registered set of grid ids and reference baselines."""


class UntrustedRecords(ValueError):
    """Unpaired splits, mixed code/config provenance or a dirty tree: never select on them."""


def check_method_lists(cfg: dict) -> None:
    """InvalidMethodLists unless main_methods is exactly the 24 grid ids (core x {e, e23} x rho x
    s) and the 6 reference baselines, each once (any order)."""
    ms = list(cfg["main_methods"])
    want = PRE_REGISTERED_GRID | REFERENCE_BASELINES
    dup = sorted({m for m in ms if ms.count(m) > 1})
    missing, extra = sorted(want - set(ms)), sorted(set(ms) - want)
    if dup or missing or extra:
        raise InvalidMethodLists(
            "main_methods must be exactly the 24 pre-registered grid ids and the 6 reference "
            f"baselines {sorted(REFERENCE_BASELINES)}: missing {missing}, unexpected {extra}, "
            f"duplicated {dup}")


def check_records(results) -> list[dict]:
    """The provenance summary; UntrustedRecords if the records are unpaired, lack a git_hash,
    config_hash or git_dirty, mix (git_hash, config_hash) combinations or were produced from a
    dirty working tree."""
    try:
        check_pairing(results)
    except ValueError as e:
        raise UntrustedRecords(str(e)) from None
    summary = provenance_summary(results)
    unknown = sum(s["n"] for s in summary
                  if s["git_hash"] is None or s["config_hash"] is None or s["git_dirty"] is None)
    if unknown:
        raise UntrustedRecords(f"{unknown} record(s) lack git_hash, config_hash or git_dirty: "
                               "unknown provenance")
    combos = {(s["git_hash"], s["config_hash"]) for s in summary}
    if len(combos) > 1:
        raise UntrustedRecords(f"mixed provenance: {len(combos)} distinct (git_hash, "
                               f"config_hash) combinations: {sorted(map(str, combos))}")
    dirty = sum(s["n"] for s in summary if s["git_dirty"] is True)
    if dirty:
        raise UntrustedRecords(f"{dirty} record(s) were produced from a dirty working tree")
    return summary


def split_methods(cfg: dict) -> tuple[list[str], list[str]]:
    """(grid ids, baseline ids) of main_methods, each in config order."""
    grid, baselines = [], []
    for mid in cfg["main_methods"]:
        spec = parse_method(mid)
        core, _, variant = spec.base.partition("_")
        if core in CORES and variant in _VARIANTS and spec.rho is not None and spec.s is not None:
            grid.append(mid)
        else:
            baselines.append(mid)
    return grid, baselines


def _mean(a: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else float("nan")


def _series(d: pd.DataFrame, ds: str, method: str, runs: list[int], col: str) -> np.ndarray:
    """The run-ordered values of one (dataset, method); IncompleteResults unless runs are complete."""
    sub = d[(d["dataset"] == ds) & (d["method"] == method)]
    sub = sub[sub["run"].isin(runs)]
    if sorted(sub["run"]) != runs:
        have = sorted(set(sub["run"]))
        raise IncompleteResults(f"{method} on {ds}: expected runs {runs[0]}..{runs[-1]}, "
                                f"found {have if have else 'none'}")
    return sub.sort_values("run")[col].to_numpy(dtype=float)


def _spec_fields(mid: str) -> dict:
    spec = parse_method(mid)
    core, _, variant = spec.base.partition("_")
    return {"method": mid, "core": core, "variant": variant, "rho": spec.rho, "s": spec.s}


def select(data: pd.DataFrame, cfg: dict) -> dict:
    """Apply the rule to a load_runs frame; returns the selection dict (see module docstring)."""
    grid, baselines = split_methods(cfg)
    if not grid or not baselines:
        raise ValueError("config needs grid configurations and reference baselines in main_methods")
    offset = int(cfg.get("run_offset", 0))
    runs = list(range(offset + 1, offset + int(cfg["runs"]) + 1))
    d = data[(data["classifier"] == CLASSIFIER) & np.isclose(data["alpha"], float(cfg["alpha"]))]
    d = d[d["method"].isin(cfg["main_methods"]) & d["dataset"].isin(cfg["datasets"])]

    mcc, nsel = {}, {}
    for ds in cfg["datasets"]:
        for m in cfg["main_methods"]:
            mcc[ds, m] = _series(d, ds, m, runs, "mcc")
            nsel[ds, m] = _series(d, ds, m, runs, "n_selected")

    table = []
    for ds in cfg["datasets"]:
        base_means = {b: _mean(mcc[ds, b]) for b in baselines}
        if any(math.isnan(v) for v in base_means.values()):
            bad = [b for b, v in base_means.items() if math.isnan(v)]
            raise IncompleteResults(f"baseline(s) {bad} on {ds} have no valid MCC")
        best = baselines[0]
        for b in baselines:
            if base_means[b] > base_means[best]:  # strict: ties keep the first in config order
                best = b
        best_mean = base_means[best]
        for m in grid:
            mean_mcc = _mean(mcc[ds, m])
            p = wilcoxon_paired(mcc[ds, m], mcc[ds, best])
            keep = ~(np.isnan(mcc[ds, m]) | np.isnan(mcc[ds, best]))
            worse = bool(signed_rank_sign(mcc[ds, m][keep] - mcc[ds, best][keep]) < 0)
            significant_loss = (not math.isnan(p)) and p < P_THRESHOLD and worse
            eligible = bool(mean_mcc >= best_mean - MARGIN - _EPS and not significant_loss)
            table.append({"method": m, "dataset": ds, "mean_mcc": mean_mcc, "best_baseline": best,
                          "best_baseline_mcc": best_mean, "p": p, "worse": worse,
                          "eligible": eligible, "mean_n_selected": _mean(nsel[ds, m]),
                          "rank": None})

    by_cfg = {m: [t for t in table if t["method"] == m] for m in grid}
    pool = [m for m in grid if all(t["eligible"] for t in by_cfg[m])]
    for t in table:
        t["eligible_overall"] = t["method"] in pool

    scores: dict[str, float] = {}
    if pool:
        ranks = {m: [] for m in pool}
        for ds in cfg["datasets"]:
            ns = np.array([_row(table, m, ds)["mean_n_selected"] for m in pool], dtype=float)
            ns = np.where(np.isnan(ns), np.inf, ns)
            for m, r in zip(pool, rankdata(ns, method="average")):
                _row(table, m, ds)["rank"] = float(r)
                ranks[m].append(float(r))
        scores = {m: float(np.mean(ranks[m])) for m in pool}

    chosen = None
    if pool:
        def key(m):
            f = _spec_fields(m)
            return (round(scores[m], 9), f["s"], f["rho"], 0 if f["variant"] == "e23" else 1,
                    f["core"])
        chosen = _spec_fields(min(pool, key=key))
    return {"rule_version": RULE_VERSION, "chosen": chosen, "table": table, "scores": scores}


def _row(table: list[dict], method: str, ds: str) -> dict:
    return next(t for t in table if t["method"] == method and t["dataset"] == ds)


def _clean(o):
    """JSON-safe copy: NaN/inf -> null, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="development results directory")
    ap.add_argument("--config", required=True, help="dev config (configs/dev.yaml)")
    ap.add_argument("--out", default=None, help="output JSON (default <results>/selection.json)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(args.out) if args.out else Path(args.results) / "selection.json"
    try:
        check_method_lists(cfg)
        provenance = check_records(args.results)
        result = select(load_runs(args.results, "main"), cfg)
    except InvalidMethodLists as e:
        print(f"dev_select: invalid config, refusing to select: {e}", file=sys.stderr)
        return 2
    except UntrustedRecords as e:
        print(f"dev_select: untrusted records, refusing to select: {e}", file=sys.stderr)
        return 2
    except IncompleteResults as e:
        print(f"dev_select: incomplete results, refusing to select: {e}", file=sys.stderr)
        return 2
    result["provenance_summary"] = provenance
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=2) + "\n")
    if result["chosen"] is None:
        print(f"dev_select: no configuration is eligible; wrote {out}", file=sys.stderr)
        return 3
    c = result["chosen"]
    print(f"chosen: {c['method']} (core={c['core']}, variant={c['variant']}, rho={c['rho']:.2f}, "
          f"s={c['s']:.2f}); score {result['scores'][c['method']]:.3f}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
