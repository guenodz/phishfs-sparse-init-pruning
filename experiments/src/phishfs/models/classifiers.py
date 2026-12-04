"""Fixed, untuned downstream classifiers behind one fit_predict entry point."""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import dnn

NAMES = ("xgb", "dnn", "rf", "svm", "lr")


def cap_rows(X, y, max_n: int, seed: int):
    """Stratified subsample to max_n rows; returned as-is when len(X) <= max_n."""
    if len(X) <= max_n:
        return X, y
    X2, _, y2, _ = train_test_split(X, y, train_size=max_n, stratify=y, random_state=seed)
    return X2, y2


def xgb_model(seed: int) -> XGBClassifier:
    """The fixed XGBoost downstream classifier (also used by the SHAP analysis)."""
    return XGBClassifier(n_estimators=300, random_state=seed, n_jobs=1,
                         tree_method="hist", eval_metric="logloss", verbosity=0)


def fit_predict(name: str, X_tr, y_tr, X_te, seed: int, cfg: dict):
    """Fit classifier `name` and score X_te.

    Returns (proba of class 1, train seconds, inference ms per 1,000 test rows).
    Settings are fixed (no tuning). SVM is trained on at most
    cfg["svm_max_train"] stratified rows and does NOT use probability=True
    (about 5x the cost): its score is sigmoid(decision_function), so the 0.5
    threshold coincides with SVC's own decision rule and rank-based AUC is
    unaffected; it is not a calibrated probability.
    """
    if name not in NAMES:
        raise ValueError(f"unknown classifier {name!r}; expected one of {NAMES}")
    if name == "dnn":
        t0 = perf_counter()
        model = dnn.train_dnn(X_tr, y_tr, seed, cfg)
        train_s = perf_counter() - t0
        t0 = perf_counter()
        proba = dnn.predict_proba(model, X_te)
        pred_s = perf_counter() - t0
    else:
        if name == "xgb":
            clf = xgb_model(seed)
            score = lambda m: m.predict_proba(X_te)[:, 1]
        elif name == "rf":
            clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
            score = lambda m: m.predict_proba(X_te)[:, 1]
        elif name == "svm":
            clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
            X_tr, y_tr = cap_rows(X_tr, y_tr, cfg["svm_max_train"], seed)
            score = lambda m: expit(m.decision_function(X_te))
        else:  # lr
            clf = LogisticRegression(max_iter=2000, random_state=seed)
            score = lambda m: m.predict_proba(X_te)[:, 1]
        t0 = perf_counter()
        clf.fit(X_tr, y_tr)
        train_s = perf_counter() - t0
        t0 = perf_counter()
        proba = score(clf)
        pred_s = perf_counter() - t0
    return np.asarray(proba, dtype=float), train_s, pred_s / len(X_te) * 1e6  # ms per 1,000 rows = s/row * 1e3 ms/s * 1e3
