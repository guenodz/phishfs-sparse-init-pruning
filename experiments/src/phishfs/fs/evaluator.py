"""Wrapper evaluator: LightGBM error on an inner stratified holdout."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_LGBM_PARAMS = {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1}


class WrapperEvaluator:
    """err(mask) = 1 - accuracy of LightGBM fit on X_fit[:, mask], scored on X_val[:, mask].

    Rows: stratified subsample to exactly `subsample` rows (if larger), then a
    stratified 70/30 inner split. Everything is seeded by `seed`.
    """

    def __init__(self, X_train, y_train, seed: int, subsample: int = 10000,
                 lgbm_params: dict | None = None):
        X = np.asarray(X_train)
        y = np.asarray(y_train)
        if len(X) > subsample:
            X, _, y, _ = train_test_split(
                X, y, train_size=subsample, stratify=y, random_state=seed)
        self.X_fit, self.X_val, self.y_fit, self.y_val = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=seed)
        self.seed = seed
        self.params = {**DEFAULT_LGBM_PARAMS, **(lgbm_params or {})}

    def __call__(self, mask: np.ndarray) -> float:
        mask = np.asarray(mask, dtype=bool)
        model = lgb.LGBMClassifier(
            **self.params, n_jobs=1, random_state=self.seed,
            deterministic=True, verbose=-1)
        model.fit(self.X_fit[:, mask], self.y_fit)
        pred = model.predict(self.X_val[:, mask])
        return float(1.0 - np.mean(pred == self.y_val))
