"""Cleaning (dedup, constant columns) and the parquet-memoized load_clean."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phishfs.data.loaders import DROPPED, LABEL_RULES, load
from phishfs.data.registry import REGISTRY

_Y = "__y__"
# Bump when clean() or the loaders change behaviour, to invalidate cached parquet files.
CLEAN_VERSION = 1


def _fingerprint(dataset_id: str) -> dict:
    """Everything the cached output depends on besides the raw file's content."""
    spec = REGISTRY.get(dataset_id)
    return {
        "sha256": spec.sha256 if spec else None,
        "dropped": list(DROPPED.get(dataset_id, ())),
        "label_rule": LABEL_RULES.get(dataset_id),
        "clean_version": CLEAN_VERSION,
    }


def clean(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Drop exact duplicate rows (all X columns plus y) and constant columns.

    Rows with identical X but different y are kept (both) and counted in
    n_conflicting (the number of rows involved). Raises TypeError if any
    column of X is non-numeric.
    """
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise TypeError(f"non-numeric columns: {bad}")
    y = np.asarray(y)
    n_raw = len(X)

    conflicting = (
        pd.Series(y, index=X.index).groupby([X[c] for c in X.columns], dropna=False).transform("nunique").gt(1)
        if len(X.columns)
        else pd.Series(False, index=X.index)
    )
    n_conflicting = int(conflicting.sum())

    full = X.assign(**{_Y: y})
    keep = ~full.duplicated().to_numpy()
    Xc = X.loc[keep].reset_index(drop=True)
    yc = y[keep]

    dropped = [c for c in Xc.columns if Xc[c].nunique(dropna=False) <= 1]
    Xc = Xc.drop(columns=dropped)
    report = {
        "n_raw": n_raw,
        "n_dupes_removed": int(n_raw - keep.sum()),
        "n_conflicting": n_conflicting,
        "dropped_constant": dropped,
    }
    return Xc, yc, report


def _cache_paths(dataset_id: str, data_dir) -> tuple[Path, Path]:
    cache = Path(data_dir) / "cache"
    return cache / f"{dataset_id}.parquet", cache / f"{dataset_id}.json"


def _load_clean_full(dataset_id: str, data_dir):
    pq, js = _cache_paths(dataset_id, data_dir)
    fp = _fingerprint(dataset_id)
    if pq.exists() and js.exists():
        report = json.loads(js.read_text())
        if report.get("fingerprint") == fp:
            df = pd.read_parquet(pq)
            return df.drop(columns=[_Y]), df[_Y].to_numpy(), report
    X, y = load(dataset_id, data_dir)
    Xc, yc, report = clean(X, y)
    report["fingerprint"] = fp
    report["n_raw_phishing"] = int((y == 1).sum())
    report["n_raw_legit"] = int((y == 0).sum())
    report["n_raw_features"] = int(X.shape[1])
    pq.parent.mkdir(parents=True, exist_ok=True)
    Xc.assign(**{_Y: yc}).to_parquet(pq)
    js.write_text(json.dumps(report))
    return Xc, yc, report


def load_clean(dataset_id: str, data_dir) -> tuple[pd.DataFrame, np.ndarray]:
    """load + clean, memoized to <data_dir>/cache/<id>.parquet."""
    X, y, _ = _load_clean_full(dataset_id, data_dir)
    return X, y


def load_clean_report(dataset_id: str, data_dir) -> dict:
    """The cleaning report for a dataset (computed and cached on first use)."""
    return _load_clean_full(dataset_id, data_dir)[2]
