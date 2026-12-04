"""Test-set metrics. Plain Python floats out, NaN where undefined."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """acc, precision, recall, f1, mcc, auc, fpr, fnr (class 1 = phishing).

    pred = proba >= threshold. precision/recall/f1 use zero_division=0. AUC is
    NaN when y_true has a single class. fpr = FP/(FP+TN) and fnr = FN/(FN+TP)
    are each NaN when their denominator is 0.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    nan = float("nan")
    # MCC from the confusion counts (identical to sklearn's matthews_corrcoef,
    # which is 0 when a margin is empty, but without its single-label warning).
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    auc = float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) == 2 else nan
    return {
        "acc": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(mcc),
        "auc": auc,
        "fpr": fp / (fp + tn) if fp + tn else nan,
        "fnr": fn / (fn + tp) if fn + tp else nan,
    }
