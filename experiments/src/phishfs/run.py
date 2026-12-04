"""One run unit per (dataset, method, run, block, alpha) -> one JSON record; resumable CLI.

    uv run python -m phishfs.run --config configs/full.yaml [--block main|ablation|sweep|all] [--workers N] [--allow-dirty]
"""
# Import order matters: phishfs (lightgbm -> xgboost -> torch) must come first.
import phishfs  # noqa: F401  isort: skip

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from phishfs import envinfo
from phishfs.config import EXPERIMENTS_DIR, load_config
from phishfs.data.preprocess import load_clean
from phishfs.fs.enhance import mi_scores
from phishfs.fs.evaluator import WrapperEvaluator
from phishfs.fs.filters import all_features
from phishfs.fs.framework import FSProblem
from phishfs.fs.registry import ENHANCED, FILTERS, EnhanceCtx, run_enhanced, run_optimizer
from phishfs.methods import parse_method
from phishfs.models.classifiers import fit_predict
from phishfs.models.metrics import compute_metrics
from phishfs.seeds import stable_seed

BLOCKS = ("main", "ablation", "sweep")
FILTER_BUDGET = 10000  # filters evaluate a short fixed candidate list; never binding
IDENTITY = ("dataset", "method", "run", "block", "alpha")
# Machine/launch-specific keys that do not change any result.
# reference_method only steers the analysis, and main_methods only chooses which jobs exist;
# neither changes what one job computes; enhancement_pairs only steers the analysis.
HASH_EXCLUDED = ("data_dir", "results_dir", "workers", "main_methods", "reference_method",
                 "enhancement_pairs", "shap_method")
MAX_POOL_REBUILDS = 3
STALL_SECONDS = 1800  # warn when no job has completed for this long


@dataclass(frozen=True)
class Job:
    dataset: str
    method: str
    run: int
    block: str
    alpha: float


def build_jobs(cfg: dict, blocks=BLOCKS) -> list[Job]:
    """Main, then ablation, then sweep. Empty blocks are skipped.

    Main and ablation runs are numbered run_offset+1 .. run_offset+runs, the sweep's
    run_offset+1 .. run_offset+sweep_runs (the offset is 0 unless a config sets it).
    """
    jobs: list[Job] = []
    alpha = float(cfg["alpha"])
    offset = int(cfg.get("run_offset", 0))
    runs = range(offset + 1, offset + int(cfg["runs"]) + 1)
    if "main" in blocks:
        jobs += [Job(d, m, r, "main", alpha)
                 for d in cfg["datasets"] for m in cfg["main_methods"] for r in runs]
    if "ablation" in blocks:
        jobs += [Job(d, m, r, "ablation", alpha)
                 for d in cfg["datasets"] for m in cfg["ablation_methods"] for r in runs]
    if "sweep" in blocks:
        jobs += [Job(d, m, r, "sweep", float(a))
                 for d in cfg["datasets"] for m in cfg["sweep_methods"]
                 for a in cfg["alpha_sweep"] for r in range(offset + 1, offset + int(cfg["sweep_runs"]) + 1)]
    return jobs


def resolve_results_dir(cfg: dict) -> Path:
    p = Path(cfg["results_dir"])
    return p if p.is_absolute() else EXPERIMENTS_DIR / p


def result_path(results_dir, job: Job) -> Path:
    return (Path(results_dir) / "raw" / job.block / job.dataset / job.method
            / f"a{float(job.alpha)!r}" / f"run_{job.run:02d}.json")


def config_hash(cfg: dict) -> str:
    """SHA-256 of the result-relevant config (paths and worker count excluded).

    run_offset is part of the hash, except at its default 0 where it is left out, so the hash of
    a config that predates run_offset (every one with offset 0) is unchanged.
    """
    kept = {k: v for k, v in cfg.items() if k not in HASH_EXCLUDED}
    if kept.get("run_offset") == 0:
        del kept["run_offset"]
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def _select(job: Job, cfg: dict, ev: WrapperEvaluator, n_features: int, seed_split: int,
            seed_opt: int):
    if job.method == "all":
        problem = FSProblem(ev, n_features, job.alpha, budget=1)
        start = time.perf_counter()
        problem.evaluate(all_features(n_features))
        return problem.to_result(time.perf_counter() - start)
    if job.method in FILTERS:
        problem = FSProblem(ev, n_features, job.alpha, budget=FILTER_BUDGET)
        start = time.perf_counter()
        FILTERS[job.method](problem, ev.X_fit, ev.y_fit, seed=seed_split)
        return problem.to_result(time.perf_counter() - start)
    problem = FSProblem(ev, n_features, job.alpha, budget=int(cfg["budget"]))
    spec = parse_method(job.method)
    if spec.base in ENHANCED:
        # E2's MI ranks come from the evaluator's fit rows only (train rows only)
        ctx = EnhanceCtx(mi_scores(ev.X_fit, ev.y_fit, seed_split), spec.rho, spec.s)
        return run_enhanced(job.method, problem, np.random.default_rng(seed_opt),
                            int(cfg["pop_size"]), ctx)
    return run_optimizer(job.method, problem, np.random.default_rng(seed_opt),
                         int(cfg["pop_size"]))


class Split(NamedTuple):
    """One run's outer split, imputed (median) and min-max scaled on the train rows only."""
    X_tr: np.ndarray
    X_te: np.ndarray
    y_tr: np.ndarray
    y_te: np.ndarray
    feature_names: list[str]
    seed_split: int
    test_idx_hash: str
    n_nan: int


def prepare_split(dataset: str, run: int, cfg: dict) -> Split:
    """The outer 70/30 stratified split of (dataset, run) and its train-only preprocessing.

    Shared by run_unit and the report code (SHAP, saturation), so both see the same rows.
    """
    X_df, y = load_clean(dataset, cfg["data_dir"])
    X = X_df.to_numpy(dtype=float)
    y = np.asarray(y).astype(int)
    seed_split = stable_seed(dataset, run)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed_split)
    test_idx_hash = hashlib.sha256(np.sort(test_idx).astype(np.int64).tobytes()).hexdigest()
    X_tr, X_te, y_tr, y_te = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    n_nan = int(np.isnan(X_tr).sum() + np.isnan(X_te).sum())
    if n_nan:
        imputer = SimpleImputer(strategy="median")
        imputer.fit(X_tr)
        X_tr, X_te = imputer.transform(X_tr), imputer.transform(X_te)
    scaler = MinMaxScaler()
    scaler.fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
    return Split(X_tr, X_te, y_tr, y_te, [str(c) for c in X_df.columns], seed_split,
                 test_idx_hash, n_nan)


def run_unit(job: Job, cfg: dict) -> dict:
    """Split, preprocess on train only, select features on train only, score downstream."""
    sp = prepare_split(job.dataset, job.run, cfg)
    X_tr, X_te, y_tr, y_te = sp.X_tr, sp.X_te, sp.y_tr, sp.y_te
    seed_split = sp.seed_split
    seed_opt = stable_seed(job.dataset, job.method, job.run)

    ev = WrapperEvaluator(X_tr, y_tr, seed_split, subsample=int(cfg["fitness_subsample"]),
                          lgbm_params=cfg["lgbm"])
    D = X_tr.shape[1]
    res = _select(job, cfg, ev, D, seed_split, seed_opt)
    spec = parse_method(job.method)

    mask = np.asarray(res.mask, dtype=bool)
    classifiers = list(cfg["classifiers"]) if job.block == "main" else ["xgb"]
    downstream = {}
    for clf in classifiers:
        proba, train_s, infer_ms = fit_predict(clf, X_tr[:, mask], y_tr, X_te[:, mask],
                                               seed_split, cfg)
        downstream[clf] = {**compute_metrics(y_te, proba), "train_time_s": float(train_s),
                           "infer_ms_per_1k": float(infer_ms)}

    return {
        "dataset": job.dataset, "method": job.method, "run": job.run, "block": job.block,
        "alpha": float(job.alpha), "method_base": spec.base, "rho": spec.rho, "s": spec.s,
        "seed_split": seed_split, "seed_opt": seed_opt,
        "test_idx_hash": sp.test_idx_hash, "n_nan_imputed": sp.n_nan,
        "n_features_total": D, "mask": mask.astype(int).tolist(),
        "feature_names": sp.feature_names, "n_selected": int(res.n_selected),
        "fitness": float(res.fitness), "err": float(res.err), "n_evals": int(res.n_evals),
        "fs_time_s": float(res.wall_time_s),
        "history": [[int(n), float(f)] for n, f in res.history],
        "improvements": [[int(n), float(f)] for n, f in res.improvements],
        "downstream": downstream,
        "config_hash": config_hash(cfg), "git_hash": envinfo.git_hash(),
        "git_dirty": envinfo.git_dirty(),
    }


def write_atomic(path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_done(path, job: Job) -> bool:
    """True iff the file exists, parses, and carries this job's identity."""
    try:
        rec = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict):
        return False
    want = {"dataset": job.dataset, "method": job.method, "run": job.run,
            "block": job.block, "alpha": float(job.alpha)}
    return all(rec.get(k) == v for k, v in want.items())


def execute(job: Job, cfg: dict, results_dir) -> str:
    """Run one job and write its record; returns the path."""
    path = result_path(results_dir, job)
    write_atomic(path, run_unit(job, cfg))
    return str(path)


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch  # already loaded by phishfs (after lightgbm/xgboost)
    torch.set_num_threads(1)


def _progress(i: int, n: int, job: Job, t0: float) -> None:
    print(f"[{i}/{n}] {job} {time.perf_counter() - t0:.1f}s", flush=True)


def _job_id(job: Job) -> str:
    return f"{job.dataset}/{job.method}/{job.run}"


def _warn_stall(last_done: float, in_flight: list[Job]) -> None:
    """Warn that nothing has completed since last_done (a perf_counter timestamp)."""
    ids = ", ".join(_job_id(j) for j in in_flight) or "none"
    secs = time.perf_counter() - last_done
    print(f"WARNING: no job completed for {secs / 60:.1f} min ({secs:.1f}s); "
          f"in flight: {ids}", file=sys.stderr, flush=True)


def run_jobs(jobs: list[Job], cfg: dict, workers: int, results_dir, fn=execute,
             max_rebuilds: int = MAX_POOL_REBUILDS,
             stall_seconds: float = STALL_SECONDS) -> list[tuple[Job, str]]:
    """Run the jobs whose results are missing; returns [(job, error)] for failures.

    fn(job, cfg, results_dir) runs one job (execute by default). With workers > 1,
    a BrokenProcessPool (a worker died, e.g. segfault or OOM kill) is logged and a
    fresh spawn pool continues with the jobs still not done, at most max_rebuilds
    times; after that every unfinished job is reported as failed.

    If no job completes for stall_seconds, a warning naming the in-flight jobs goes to
    stderr, and repeats every further stall_seconds; nothing is killed.
    """
    pending = [j for j in jobs if not is_done(result_path(results_dir, j), j)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} done, {len(pending)} to run",
          flush=True)
    failures: dict[Job, str] = {}
    t0 = time.perf_counter()
    if workers <= 1:
        current: list[Job] = []
        last_done = [time.perf_counter()]
        last_warn = [last_done[0]]
        stop = threading.Event()

        def watchdog():
            while not stop.wait(stall_seconds / 4):
                now = time.perf_counter()
                if now - max(last_done[0], last_warn[0]) >= stall_seconds * 0.999:
                    _warn_stall(last_done[0], list(current))
                    last_warn[0] = now

        threading.Thread(target=watchdog, daemon=True).start()
        try:
            for i, job in enumerate(pending, 1):
                current[:] = [job]
                try:
                    fn(job, cfg, results_dir)
                except Exception as e:  # keep going; report at the end
                    failures[job] = repr(e)
                last_done[0] = time.perf_counter()
                _progress(i, len(pending), job, t0)
        finally:
            stop.set()
        return list(failures.items())

    os.environ["OMP_NUM_THREADS"] = "1"
    ctx = multiprocessing.get_context("spawn")
    rebuilds = 0
    while True:
        todo = [j for j in pending
                if j not in failures and not is_done(result_path(results_dir, j), j)]
        if not todo:
            break
        broken = None
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_init_worker) as pool:
            futs = {pool.submit(fn, j, cfg, results_dir): j for j in todo}
            waiting = set(futs)
            last_done = time.perf_counter()
            n_done = 0
            while waiting:
                done, waiting = wait(waiting, timeout=stall_seconds,
                                     return_when=FIRST_COMPLETED)
                if not done:
                    _warn_stall(last_done, [futs[f] for f in futs
                                            if f in waiting and f.running()])
                    continue  # the next wait times out stall_seconds later: repeat warning
                last_done = time.perf_counter()
                for fut in done:
                    job = futs[fut]
                    try:
                        fut.result()
                    except BrokenProcessPool as e:
                        broken = e
                        continue
                    except Exception as e:
                        failures[job] = repr(e)
                    n_done += 1
                    _progress(n_done, len(todo), job, t0)
        if broken is None:
            break
        if rebuilds >= max_rebuilds:
            for j in todo:
                if j not in failures and not is_done(result_path(results_dir, j), j):
                    failures[j] = (f"BrokenProcessPool: gave up after {rebuilds} "
                                   f"pool rebuild(s): {broken!r}")
            print(f"process pool broke again; giving up after {rebuilds} rebuild(s)",
                  file=sys.stderr, flush=True)
            break
        rebuilds += 1
        print(f"process pool broke ({broken!r}); rebuilding "
              f"({rebuilds}/{max_rebuilds})", file=sys.stderr, flush=True)
    return list(failures.items())


def _refuse(msg: str):
    print(f"error: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def check_provenance(results_dir, cfg: dict, allow_dirty: bool) -> None:
    """Refuse (SystemExit 2) to add to results made by other code/config, or from a dirty tree.

    Scans <results_dir>/raw/**/run_*.json (*.tmp and unparsable files are ignored) and
    compares each record's config_hash and git_hash with the current ones. A record
    without those fields counts as a mismatch. allow_dirty skips both checks.
    """
    if allow_dirty:
        print("WARNING: --allow-dirty: provenance checks skipped; the results of this run "
              "may mix code versions", file=sys.stderr, flush=True)
        return
    if envinfo.git_dirty():
        _refuse("the working tree has uncommitted changes, so results would not be "
                "reproducible from a commit. Commit them, or pass --allow-dirty to override.")
    want = {"config_hash": config_hash(cfg), "git_hash": envinfo.git_hash()}
    for path in sorted((Path(results_dir) / "raw").glob("**/run_*.json")):
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        for key, cur in want.items():
            if rec.get(key) != cur:
                _refuse(f"{path} was produced by different code or config "
                        f"({key}: record {rec.get(key)!r}, current {cur!r}). Use a fresh "
                        f"results_dir, or pass --allow-dirty to override.")


def warm_cache(jobs: list[Job], data_dir) -> None:
    """Build each dataset's clean parquet once, before workers race to create it."""
    for ds in sorted({j.dataset for j in jobs}):
        load_clean(ds, data_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="phishfs.run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="skip the clean-tree and results-provenance checks")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    workers = args.workers if args.workers is not None else int(cfg["workers"])
    results_dir = resolve_results_dir(cfg)
    check_provenance(results_dir, cfg, args.allow_dirty)
    envinfo.snapshot(results_dir)
    blocks = BLOCKS if args.block == "all" else (args.block,)
    jobs = build_jobs(cfg, blocks)
    warm_cache(jobs, cfg["data_dir"])
    failures = run_jobs(jobs, cfg, workers, results_dir)
    for job, err in failures:
        print(f"FAILED {job}: {err}", file=sys.stderr)
    if failures:
        raise SystemExit(f"{len(failures)} job(s) failed")
    return 0


if __name__ == "__main__":
    main()
