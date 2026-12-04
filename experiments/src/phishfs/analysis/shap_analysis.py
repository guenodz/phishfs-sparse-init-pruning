"""TreeSHAP on XGBoost trained with the reference method's frequently selected subset (spec 8.6)."""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

with warnings.catch_warnings():
    # shap 0.51 calls Colormap.set_bad/set_over/set_under at import (pending deprecation
    # in matplotlib 3.11); harmless, and not ours to fix.
    warnings.filterwarnings("ignore", r"The set_\w+ function will be deprecated",
                            PendingDeprecationWarning)
    import shap  # noqa: E402  (phishfs is already imported: lightgbm/xgboost/torch first)

from phishfs.analysis.common import (DOUBLE_COL_IN, apply_plot_style, dataset_label,  # noqa: E402
                                     escape_tex, fmt, tex_table, write_text)
from phishfs.models.classifiers import xgb_model  # noqa: E402
from phishfs.run import prepare_split  # noqa: E402

SUBSET_THRESHOLD = 0.5
N_ROWS = 2000
TOP_K = 15
SHAP_RUN = 1


def shap_subset(masks, threshold: float = SUBSET_THRESHOLD):
    """Indices of features selected in >= threshold of the runs, and every feature's frequency."""
    freq = np.asarray(masks, dtype=float).mean(axis=0)
    return np.flatnonzero(freq >= threshold), freq


def explain(X_tr, y_tr, X_te, seed: int, n_rows: int = N_ROWS):
    """Fit the downstream XGBoost; TreeSHAP values on n_rows test rows drawn with rng(0)."""
    model = xgb_model(seed).fit(X_tr, y_tr)
    rows = np.sort(np.random.default_rng(0).choice(len(X_te), size=min(n_rows, len(X_te)),
                                                   replace=False))
    X_s = np.asarray(X_te)[rows]
    sv = np.asarray(shap.TreeExplainer(model).shap_values(X_s))
    return sv, X_s


def top_features(sv, names, k: int = TOP_K) -> pd.DataFrame:
    imp = np.abs(sv).mean(axis=0)
    df = pd.DataFrame({"feature": list(names), "mean_abs_shap": imp})
    return df.sort_values("mean_abs_shap", ascending=False, kind="stable").head(k).reset_index(
        drop=True)


def top_table(top: pd.DataFrame, freq_subset, names, dataset: str,
              reference_name: str = "ABHHO") -> str:
    freq = dict(zip(names, freq_subset))
    rows = [[str(i + 1), escape_tex(r.feature), fmt(r.mean_abs_shap, 4), fmt(freq[r.feature], 2)]
            for i, r in enumerate(top.itertuples())]
    caption = (f"{dataset_label(dataset, tex=True)}: top features by mean $|$SHAP$|$ (TreeSHAP, "
               "log-odds units) of XGBoost trained on run 1's training split with the features "
               f"{reference_name} selected in at least 50\\% of its runs, explained on "
               f"{N_ROWS:,} seeded test rows. Last column: {reference_name} selection frequency.")
    return tex_table(caption, f"tab:shap_top15_{dataset}", "rlcc",
                     ["Rank", "Feature", "Mean $|$SHAP$|$", f"{reference_name} freq."],
                     rows)


def beeswarm(sv, X, names, path) -> None:
    apply_plot_style()
    shap.summary_plot(sv, X, feature_names=list(names), max_display=TOP_K, show=False,
                      plot_size=(DOUBLE_COL_IN, 0.3 * min(TOP_K, len(names)) + 1.5),
                      color_bar_label="Feature value (scaled)",
                      cmap=plt.get_cmap("cividis"))  # monotone lightness: grayscale-safe
    fig = plt.gcf()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def run_shap(dataset: str, ref_masks, record_names, cfg: dict, tables_dir, figures_dir,
             reference_name: str = "ABHHO") -> bool:
    """Write shap_<dataset>.pdf and shap_top15_<dataset>.tex; False (with a note) if skipped.

    ref_masks are the reference method's masks (runs x features); reference_name is its
    display name, used in the table caption.
    """
    idx, freq = shap_subset(ref_masks)
    if not len(idx):
        print(f"skipping SHAP for {dataset}: no feature in >= 50% of {reference_name} runs")
        return False
    sp = prepare_split(dataset, SHAP_RUN, cfg)
    if sp.feature_names != list(record_names):
        print(f"skipping SHAP for {dataset}: data columns differ from the recorded features")
        return False
    names = [sp.feature_names[i] for i in idx]
    sv, X_s = explain(sp.X_tr[:, idx], sp.y_tr, sp.X_te[:, idx], sp.seed_split)
    beeswarm(sv, X_s, names, figures_dir / f"shap_{dataset}.pdf")
    write_text(tables_dir / f"shap_top15_{dataset}.tex",
               top_table(top_features(sv, names), freq[idx], names, dataset, reference_name))
    return True
