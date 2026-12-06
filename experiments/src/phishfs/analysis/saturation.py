"""PhiUSIIL saturation (spec 8.8): how well each single feature predicts the label."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from phishfs.analysis.common import (DOUBLE_COL_IN, OKABE_ITO, apply_plot_style,  # noqa: E402
                                     escape_tex, pm, tex_table, write_text)
from phishfs.run import prepare_split  # noqa: E402

DATASET = "phiusiil"
N_SAMPLE = 50_000
TOP = 10
FIG_TOP = 20  # features shown in the figure (best first); the rest add nothing to the point
HIGHLIGHT = "URLSimilarityIndex"


def _sample(X, y, n_sample: int, seed: int):
    if len(y) <= n_sample:
        return np.asarray(X), np.asarray(y)
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n_sample, stratify=y, random_state=seed)
    return X_s, y_s


def single_feature_accuracy(X, y, names, n_sample: int = N_SAMPLE, seed: int = 0) -> pd.DataFrame:
    """5-fold stratified CV accuracy of a depth-3 tree on each feature alone.

    Uses a stratified sample of n_sample rows (random_state=seed). Sorted best first.
    """
    X, y = _sample(X, y, n_sample, seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for j, name in enumerate(names):
        scores = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0),
                                 X[:, [j]], y, cv=cv, scoring="accuracy")
        rows.append({"feature": name, "acc_mean": float(scores.mean()),
                     "acc_std": float(scores.std(ddof=1))})
    res = pd.DataFrame(rows).sort_values("acc_mean", ascending=False, kind="stable")
    res.attrs["majority"] = float(max(y.mean(), 1 - y.mean()))
    res.attrs["n_rows"] = int(len(y))
    return res.reset_index(drop=True)


def saturation_table(res: pd.DataFrame, majority: float, n_rows: int, top: int = TOP) -> str:
    rows = [[str(i + 1), escape_tex(r.feature), pm(r.acc_mean, r.acc_std, 4)]
            for i, r in enumerate(res.head(top).itertuples())]
    caption = ("PhiUSIIL saturation: the most predictive single features. Accuracy of a "
               "depth-3 decision tree on one feature, 5-fold stratified cross-validation "
               f"(mean $\\pm$ std over folds) on a stratified sample of {n_rows:,} rows of run "
               f"1's training split. Majority-class accuracy: {majority:.4f}.")
    return tex_table(caption, "tab:saturation", "rlc", ["Rank", "Feature", "CV accuracy"], rows)


def saturation_figure(res: pd.DataFrame, majority: float, top: int = FIG_TOP):
    apply_plot_style()
    res = res.head(top)
    n = len(res)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN / 2, 0.12 * n + 1.0))
    y = np.arange(n)[::-1]
    colors = [OKABE_ITO[0] if f == HIGHLIGHT else OKABE_ITO[5] for f in res["feature"]]
    ax.barh(y, res["acc_mean"], xerr=res["acc_std"], color=colors, height=0.7,
            error_kw={"elinewidth": 0.5})
    ax.axvline(majority, color="black", ls="--", lw=0.8, label=f"Majority class ({majority:.3f})")
    ax.set_yticks(y, [f.replace("$", r"\$") for f in res["feature"]], fontsize=6)
    ax.set_xlim(0.0, 1.0)  # untruncated bars: lengths stay proportional to accuracy
    ax.set_xlabel("Single-feature CV accuracy (depth-3 tree)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    return fig


def run_saturation(cfg: dict, tables_dir, figures_dir) -> None:
    sp = prepare_split(DATASET, 1, cfg)
    res = single_feature_accuracy(sp.X_tr, sp.y_tr, sp.feature_names)
    majority, n_rows = res.attrs["majority"], res.attrs["n_rows"]
    write_text(tables_dir / "saturation.tex", saturation_table(res, majority, n_rows))
    fig = saturation_figure(res, majority)
    path = figures_dir / "saturation.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
