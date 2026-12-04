"""Load raw run records written by phishfs.run into tidy tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_COLS = ["acc", "precision", "recall", "f1", "mcc", "auc", "fpr", "fnr"]
COLUMNS = (["dataset", "method", "alpha", "run", "classifier"] + METRIC_COLS
           + ["train_time_s", "infer_ms_per_1k", "n_selected", "fitness", "err", "fs_time_s"])
_PER_CLF = METRIC_COLS + ["train_time_s", "infer_ms_per_1k"]
_PER_RUN = ["n_selected", "fitness", "err", "fs_time_s"]


def _records(results_dir, block: str):
    """Yield every parsed record of a block (``*.json`` only; ``*.tmp`` is ignored)."""
    root = Path(results_dir) / "raw" / block
    for path in sorted(root.glob("*/*/*/run_*.json")):
        yield json.loads(path.read_text())


def _all_records(results_dir):
    """Every parsed record of every block."""
    root = Path(results_dir) / "raw"
    for path in sorted(root.glob("*/*/*/*/run_*.json")):
        yield json.loads(path.read_text())


def provenance_summary(results_dir) -> list[dict]:
    """One dict per distinct (git_hash, config_hash, git_dirty) with its record count ``n``."""
    counts: dict = {}
    for rec in _all_records(results_dir):
        key = (rec.get("git_hash"), rec.get("config_hash"), rec.get("git_dirty"))
        counts[key] = counts.get(key, 0) + 1
    return [{"git_hash": g, "config_hash": c, "git_dirty": d, "n": n}
            for (g, c, d), n in sorted(counts.items(), key=lambda kv: tuple(map(str, kv[0])))]


def check_pairing(results_dir) -> None:
    """Raise ValueError if test_idx_hash differs within a (dataset, run) across all records.

    Methods are paired by run, which is only valid if they share one test split. Records
    without a test_idx_hash are skipped.
    """
    hashes: dict = {}
    for rec in _all_records(results_dir):
        h = rec.get("test_idx_hash")
        if h is not None:
            hashes.setdefault((rec["dataset"], int(rec["run"])), set()).add(h)
    bad = sorted((k, sorted(v)) for k, v in hashes.items() if len(v) > 1)
    if bad:
        raise ValueError("unpaired data: differing test_idx_hash within (dataset, run): "
                         + "; ".join(f"({d}, run {r}): {len(v)} splits" for (d, r), v in bad))


def load_progress(results_dir, block: str) -> dict:
    """{(dataset, method, alpha): [{"history", "improvements"}]}, ordered by run.

    Record-like inputs for compare.evals_to_best; ``improvements`` is None for old records.
    """
    grouped: dict = {}
    for rec in _records(results_dir, block):
        key = (rec["dataset"], rec["method"], float(rec["alpha"]))
        grouped.setdefault(key, []).append((int(rec["run"]), {
            "history": rec["history"], "improvements": rec.get("improvements")}))
    return {key: [r for _, r in sorted(items, key=lambda t: t[0])]
            for key, items in grouped.items()}


def load_runs(results_dir, block: str) -> pd.DataFrame:
    """One row per (record, classifier)."""
    rows = []
    for rec in _records(results_dir, block):
        base = {"dataset": rec["dataset"], "method": rec["method"],
                "alpha": float(rec["alpha"]), "run": int(rec["run"])}
        base.update({k: rec[k] for k in _PER_RUN})
        for clf, vals in rec["downstream"].items():
            rows.append({**base, "classifier": clf, **{k: vals[k] for k in _PER_CLF}})
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["dataset", "method", "alpha", "run", "classifier"],
                          kind="stable").reset_index(drop=True)


def load_masks(results_dir, block: str) -> dict:
    """{(dataset, method, alpha): bool ndarray (R, D)}, rows ordered by run."""
    grouped: dict = {}
    for rec in _records(results_dir, block):
        key = (rec["dataset"], rec["method"], float(rec["alpha"]))
        grouped.setdefault(key, []).append((int(rec["run"]), rec["mask"]))
    return {key: np.asarray([m for _, m in sorted(items, key=lambda t: t[0])], dtype=bool)
            for key, items in grouped.items()}


def load_histories(results_dir, block: str) -> dict:
    """{(dataset, method, alpha): [ndarray (k, 2) of (n_evals, best_fitness)]}, ordered by run."""
    grouped: dict = {}
    for rec in _records(results_dir, block):
        key = (rec["dataset"], rec["method"], float(rec["alpha"]))
        hist = np.asarray(rec["history"], dtype=float).reshape(-1, 2)
        grouped.setdefault(key, []).append((int(rec["run"]), hist))
    return {key: [h for _, h in sorted(items, key=lambda t: t[0])]
            for key, items in grouped.items()}


def load_feature_names(results_dir, block: str) -> dict:
    """{dataset: [feature names]} as recorded by the runs (first record per dataset)."""
    names: dict = {}
    for rec in _records(results_dir, block):
        names.setdefault(rec["dataset"], list(rec["feature_names"]))
    return names
