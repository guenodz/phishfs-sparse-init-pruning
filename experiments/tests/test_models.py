import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from phishfs.config import DEFAULTS
from phishfs.models import classifiers, dnn
from phishfs.models.classifiers import cap_rows, fit_predict
from phishfs.models.metrics import compute_metrics


def _cfg(**over):
    cfg = {"dnn": dict(DEFAULTS["dnn"], max_epochs=15), "svm_max_train": DEFAULTS["svm_max_train"]}
    cfg.update(over)
    return cfg


def _data():
    X, y = make_classification(4000, 20, n_informative=5, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0)
    sc = MinMaxScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_te), y_tr, y_te


def test_metrics_known_values():
    m = compute_metrics(np.array([1, 1, 0, 0]), np.array([.9, .1, .2, .8]))
    assert m["acc"] == .5 and m["precision"] == .5 and m["recall"] == .5
    assert m["fpr"] == .5 and m["fnr"] == .5 and m["mcc"] == 0
    assert all(type(v) is float for v in m.values())


@pytest.mark.filterwarnings("error")
def test_metrics_degenerate():
    # all-negative predictions: precision 0 (zero_division=0), no exception
    m = compute_metrics(np.array([1, 1, 0, 0]), np.array([.1, .2, .3, .4]))
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["mcc"] == 0.0
    assert m["fpr"] == 0.0 and m["fnr"] == 1.0
    # single-class y_true: auc nan; the empty-denominator rate is nan
    m = compute_metrics(np.array([1, 1, 1]), np.array([.9, .8, .1]))
    assert np.isnan(m["auc"]) and np.isnan(m["fpr"])
    assert m["fnr"] == pytest.approx(1 / 3)
    m = compute_metrics(np.array([0, 0]), np.array([.1, .2]))
    assert np.isnan(m["auc"]) and np.isnan(m["fnr"]) and m["fpr"] == 0.0


def test_metrics_mcc_matches_sklearn():
    from sklearn.metrics import matthews_corrcoef
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 50)
        p = rng.random(50)
        assert compute_metrics(y, p)["mcc"] == pytest.approx(
            matthews_corrcoef(y, p >= 0.5))


def test_metrics_threshold_is_inclusive():
    m = compute_metrics(np.array([1, 0]), np.array([.5, .5]))
    assert m["recall"] == 1.0 and m["fpr"] == 1.0


def test_cap_rows():
    X = np.arange(2000, dtype=float).reshape(1000, 2)
    y = np.r_[np.ones(100, int), np.zeros(900, int)]
    X2, y2 = cap_rows(X, y, 200, seed=0)
    assert len(X2) == len(y2) == 200 and y2.sum() == 20  # stratified
    X3, y3 = cap_rows(X, y, 1000, seed=0)
    assert X3 is X and y3 is y
    Xa, _ = cap_rows(X, y, 200, seed=0)
    assert np.array_equal(X2, Xa)  # deterministic


@pytest.mark.parametrize("name", ["xgb", "dnn", "rf", "svm", "lr"])
def test_classifier_learns(name):
    from sklearn.metrics import matthews_corrcoef
    X_tr, X_te, y_tr, y_te = _data()
    proba, train_s, inf_ms = fit_predict(name, X_tr, y_tr, X_te, 0, _cfg())
    assert proba.shape == (len(X_te),)
    assert proba.min() >= 0 and proba.max() <= 1
    assert train_s > 0 and inf_ms >= 0
    mcc = matthews_corrcoef(y_te, proba >= 0.5)
    print(f"{name}: mcc={mcc:.4f} train_s={train_s:.2f} inf_ms/1k={inf_ms:.2f}")
    assert mcc > 0.7


def test_inference_time_unit_is_ms_per_1000_rows(monkeypatch):
    X_tr, X_te, y_tr, _ = _data()
    # fit_predict reads the clock 4 times: fit start/end, predict start/end.
    ticks = iter([0.0, 1.0, 10.0, 10.5])  # predict takes 0.5 s
    monkeypatch.setattr(classifiers, "perf_counter", lambda: next(ticks))
    _, train_s, inf_ms = fit_predict("lr", X_tr, y_tr, X_te, 0, _cfg())
    assert train_s == 1.0
    assert inf_ms == pytest.approx(0.5 / len(X_te) * 1e6)  # ms per 1,000 rows


def test_unknown_classifier():
    X_tr, X_te, y_tr, _ = _data()
    with pytest.raises(ValueError):
        fit_predict("nope", X_tr, y_tr, X_te, 0, _cfg())


def test_svm_training_cap(monkeypatch):
    X_tr, X_te, y_tr, _ = _data()
    seen = {}
    real_cap = classifiers.cap_rows

    def spy(X, y, max_n, seed):
        out = real_cap(X, y, max_n, seed)
        seen["in"], seen["out"], seen["max_n"] = len(X), len(out[0]), max_n
        return out

    fitted = {}
    real_svc = classifiers.SVC

    class SpySVC(real_svc):
        def fit(self, X, y, *a, **k):
            fitted["n"] = len(X)
            return super().fit(X, y, *a, **k)

    monkeypatch.setattr(classifiers, "cap_rows", spy)
    monkeypatch.setattr(classifiers, "SVC", SpySVC)
    fit_predict("svm", X_tr, y_tr, X_te, 0, _cfg(svm_max_train=500))
    assert seen == {"in": len(X_tr), "out": 500, "max_n": 500}
    assert fitted["n"] == 500


def test_dnn_pos_weight():
    rng = np.random.default_rng(0)
    X = rng.random((1000, 6)).astype(np.float32)
    y = np.r_[np.ones(300, int), np.zeros(700, int)]
    cfg = _cfg()
    cfg["dnn"]["max_epochs"] = 1
    model = dnn.train_dnn(X, y, 0, cfg)
    assert float(model.pos_weight) == pytest.approx(700 / 300, rel=1e-5)


def test_dnn_deterministic():
    X_tr, X_te, y_tr, _ = _data()
    cfg = _cfg()
    cfg["dnn"]["max_epochs"] = 5
    p1 = dnn.predict_proba(dnn.train_dnn(X_tr, y_tr, 3, cfg), X_te)
    p2 = dnn.predict_proba(dnn.train_dnn(X_tr, y_tr, 3, cfg), X_te)
    assert np.array_equal(p1, p2)
    p3 = dnn.predict_proba(dnn.train_dnn(X_tr, y_tr, 4, cfg), X_te)
    assert not np.array_equal(p1, p3)
