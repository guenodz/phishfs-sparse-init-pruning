"""Run unit, job inventory, resumable CLI and the test-leakage guard."""
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from phishfs import envinfo
from phishfs import run as run_mod
from phishfs.config import EXPERIMENTS_DIR, load_config
from phishfs.data.loaders import LOADERS
from phishfs.fs.evaluator import WrapperEvaluator
from phishfs.run import (Job, build_jobs, config_hash, is_done, main, result_path,
                         run_jobs, run_unit, write_atomic)
from phishfs.seeds import stable_seed

CONFIGS = EXPERIMENTS_DIR / "configs"
N_ROWS, N_FEAT = 3000, 20
MAIN_METHODS = ["abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa", "mi", "l1lr", "all"]
SCHEMA = {
    "dataset", "method", "run", "block", "alpha", "seed_split", "seed_opt",
    "n_features_total", "mask", "feature_names", "n_selected", "fitness", "err",
    "n_evals", "fs_time_s", "history", "downstream", "config_hash", "git_hash",
    "test_idx_hash", "n_nan_imputed", "git_dirty", "improvements",
    "method_base", "rho", "s",
}
METRICS = {"acc", "precision", "recall", "f1", "mcc", "auc", "fpr", "fnr",
           "train_time_s", "infer_ms_per_1k"}


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch):
    """The suite runs on a working tree that is usually dirty; the provenance gate would refuse it."""
    monkeypatch.setattr(envinfo, "git_dirty", lambda: False)


def _synthetic_frame():
    """make_classification with column 0 replaced by a unique row id, plus a few NaNs."""
    X, y = make_classification(N_ROWS, N_FEAT, n_informative=6, random_state=0)
    X[:, 0] = np.arange(N_ROWS)
    X[np.arange(5, N_ROWS, 97), 3] = np.nan
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEAT)])
    return df, y.astype(int)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    """Register the "synthetic" dataset and return a matching small config."""
    monkeypatch.setitem(LOADERS, "synthetic", lambda data_dir: _synthetic_frame())
    cfg = load_config(CONFIGS / "smoke.yaml")
    cfg.update(datasets=["synthetic"], runs=1, budget=60, sweep_runs=0,
               classifiers=["xgb", "lr"], data_dir=tmp_path / "data",
               results_dir=str(tmp_path / "results"), workers=1)
    return cfg


def _write_cfg(cfg, tmp_path):
    path = tmp_path / "cfg.yaml"
    out = {k: v for k, v in cfg.items() if k not in ("lgbm", "dnn")}
    out["data_dir"] = str(cfg["data_dir"])
    path.write_text(yaml.safe_dump(out))
    return path


def test_job_counts_full():
    jobs = build_jobs(load_config(CONFIGS / "full.yaml"))
    by = Counter(j.block for j in jobs)
    assert by == {"main": 1200, "ablation": 120, "sweep": 720}
    assert len(set(jobs)) == len(jobs)
    assert {j.method for j in jobs if j.block == "main"} == set(MAIN_METHODS)
    assert {j.alpha for j in jobs if j.block != "sweep"} == {0.99}
    assert {j.alpha for j in jobs if j.block == "sweep"} == {0.9, 0.95, 0.999}


def test_job_blocks_skipped_when_empty():
    cfg = load_config(CONFIGS / "pilot.yaml")
    by = Counter(j.block for j in build_jobs(cfg))
    assert by == {"main": 60}


def test_stable_seed_is_stable():
    assert stable_seed("tan2018", 3) == stable_seed("tan2018", 3) != stable_seed("tan2018", 4)
    assert 0 <= stable_seed("x") < 2**32
    assert stable_seed("tan2018", "abhho", 3) != stable_seed("tan2018", "bhho", 3)


def test_result_path_layout(tmp_path):
    job = Job("tan2018", "abhho", 3, "sweep", 0.95)
    assert result_path(tmp_path, job) == (
        tmp_path / "raw" / "sweep" / "tan2018" / "abhho" / "a0.95" / "run_03.json")


def test_paired_splits(synthetic):
    a = run_unit(Job("synthetic", "mi", 1, "main", 0.99), synthetic)
    b = run_unit(Job("synthetic", "all", 1, "main", 0.99), synthetic)
    c = run_unit(Job("synthetic", "all", 2, "main", 0.99), synthetic)
    assert a["test_idx_hash"] == b["test_idx_hash"] != c["test_idx_hash"]
    assert a["seed_split"] == b["seed_split"] != c["seed_split"]
    assert a["seed_opt"] != b["seed_opt"]
    assert b["n_selected"] == N_FEAT and b["n_evals"] == 1
    assert b["n_nan_imputed"] > 0


def test_no_test_leakage(synthetic, monkeypatch):
    seen = {"imputer": [], "scaler": [], "evaluator": []}
    scalers, imputers, downstream, evaluators, mi_calls = [], [], [], [], []

    orig_imp, orig_sc, orig_ev = SimpleImputer.fit, MinMaxScaler.fit, WrapperEvaluator.__init__

    def imp_fit(self, X, y=None):
        seen["imputer"].append(np.asarray(X)[:, 0].copy())
        imputers.append(self)
        return orig_imp(self, X, y)

    def sc_fit(self, X, y=None):
        seen["scaler"].append(np.asarray(X)[:, 0].copy())
        scalers.append(self)
        return orig_sc(self, X, y)

    def ev_init(self, X_train, y_train, *args, **kwargs):
        sc = scalers[-1]  # the scaler fitted for this unit; invert column 0 to row ids
        col = np.asarray(X_train)[:, 0] * sc.data_range_[0] + sc.data_min_[0]
        seen["evaluator"].append(col)
        evaluators.append(self)
        return orig_ev(self, X_train, y_train, *args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", imp_fit)
    monkeypatch.setattr(MinMaxScaler, "fit", sc_fit)
    monkeypatch.setattr(WrapperEvaluator, "__init__", ev_init)

    orig_fp = run_mod.fit_predict

    def fp(name, X_tr, y_tr, X_te, seed, cfg):
        downstream.append((np.array(X_tr), np.array(X_te), scalers[-1], imputers[-1]))
        return orig_fp(name, X_tr, y_tr, X_te, seed, cfg)

    monkeypatch.setattr(run_mod, "fit_predict", fp)

    orig_mi = run_mod.mi_scores

    def mi(X, y, seed):
        mi_calls.append((X, y, seed, evaluators[-1], scalers[-1]))
        return orig_mi(X, y, seed)

    monkeypatch.setattr(run_mod, "mi_scores", mi)

    synthetic["budget"] = 40
    masks = []
    for method in ("abhho", "mi", "all", "so_e@r0.25_s0.10"):
        n_before = len(downstream)
        rec = run_unit(Job("synthetic", method, 1, "main", 0.99), synthetic)
        masks += [np.array(rec["mask"], dtype=bool)] * (len(downstream) - n_before)

    _, y = _synthetic_frame()
    train_ids, test_ids = train_test_split(
        np.arange(N_ROWS), test_size=0.3, stratify=y,
        random_state=stable_seed("synthetic", 1))
    for name, arrays in seen.items():
        assert arrays, f"{name} never fitted"
        for col in arrays:
            ids = set(np.rint(col).astype(int).tolist())
            assert ids == set(train_ids.tolist()), name
            assert not ids & set(test_ids.tolist()), name

    # Downstream classifiers: train on exactly the train rows, score exactly the test
    # rows, in split order, restricted to the selected columns.
    X_raw = _synthetic_frame()[0].to_numpy(dtype=float)
    assert len(downstream) == 4 * len(synthetic["classifiers"])
    checked_ids = 0
    for (X_tr, X_te, sc, imp), mask in zip(downstream, masks):
        for got, ids in ((X_tr, train_ids), (X_te, test_ids)):
            want = sc.transform(imp.transform(X_raw[ids]))[:, mask]
            np.testing.assert_allclose(got, want)
            if mask[0]:  # id column selected: recover the row ids directly
                rec_ids = np.rint(got[:, 0] * sc.data_range_[0] + sc.data_min_[0]).astype(int)
                assert np.array_equal(rec_ids, ids)
                checked_ids += 1
    assert checked_ids >= 2 * len(synthetic["classifiers"])  # at least the "all" unit

    # E2's MI scores: computed once (enhanced unit only), from exactly the evaluator's
    # training subsample (same arrays), whose rows are all outer-train rows.
    assert len(mi_calls) == 1
    X_mi, y_mi, seed_mi, ev, sc = mi_calls[0]
    assert X_mi is ev.X_fit and y_mi is ev.y_fit
    assert seed_mi == stable_seed("synthetic", 1)
    mi_ids = set(np.rint(X_mi[:, 0] * sc.data_range_[0] + sc.data_min_[0]).astype(int).tolist())
    assert mi_ids and mi_ids <= set(train_ids.tolist())
    assert not mi_ids & set(test_ids.tolist())
    assert len(mi_ids) == len(X_mi) < len(train_ids)  # a strict, duplicate-free subsample


def test_run_unit_enhanced(synthetic):
    synthetic["budget"] = 80
    rec = run_unit(Job("synthetic", "so_e@r0.25_s0.10", 1, "ablation", 0.99), synthetic)
    assert (rec["method"], rec["method_base"]) == ("so_e@r0.25_s0.10", "so_e")
    assert rec["rho"] == 0.25 and rec["s"] == 0.10
    assert rec["n_evals"] == 80
    assert set(rec) == SCHEMA and set(rec["downstream"]) == {"xgb"}
    assert sum(rec["mask"]) == rec["n_selected"] >= 1
    assert rec["seed_opt"] == stable_seed("synthetic", "so_e@r0.25_s0.10", 1)
    # the other families dispatch too, and ga_e needs no E1
    for mid, rho, s in (("dbo_e1", None, None), ("wo_e12@r0.10", 0.10, None),
                        ("wo_e2@r0.25", 0.25, None), ("ga_e@r0.25_s0.25", 0.25, 0.25)):
        r = run_unit(Job("synthetic", mid, 1, "ablation", 0.99), synthetic)
        assert (r["method_base"], r["rho"], r["s"]) == (mid.split("@")[0], rho, s)
        assert r["n_evals"] == 80
    # a plain method records no parameters
    r = run_unit(Job("synthetic", "ga", 1, "ablation", 0.99), synthetic)
    assert (r["method_base"], r["rho"], r["s"]) == ("ga", None, None)


def test_partial_file_is_redone(synthetic, tmp_path):
    synthetic["ablation_methods"] = ["all", "mi"]
    cfg_path = _write_cfg(synthetic, tmp_path)
    res = tmp_path / "results"
    p_all = result_path(res, Job("synthetic", "all", 1, "ablation", 0.99))
    p_mi = result_path(res, Job("synthetic", "mi", 1, "ablation", 0.99))
    p_all.parent.mkdir(parents=True)
    p_all.write_text('{"dataset": "synthetic", "meth')  # truncated
    p_mi.parent.mkdir(parents=True)
    done = {"dataset": "synthetic", "method": "mi", "run": 1, "block": "ablation",
            "alpha": 0.99, "sentinel": True,
            "config_hash": config_hash(load_config(cfg_path)), "git_hash": envinfo.git_hash()}
    p_mi.write_text(json.dumps(done))

    main(["--config", str(cfg_path), "--block", "ablation", "--workers", "1"])

    rec = json.loads(p_all.read_text())
    assert rec["method"] == "all" and SCHEMA <= set(rec)
    assert json.loads(p_mi.read_text()) == done  # complete file skipped
    assert not list(res.rglob("*.tmp"))
    assert (res / "env").is_dir() and any((res / "env").iterdir())


def test_smoke_end_to_end(synthetic, tmp_path):
    cfg_path = _write_cfg(synthetic, tmp_path)
    main(["--config", str(cfg_path), "--block", "main", "--workers", "1"])
    res = tmp_path / "results"
    files = sorted(res.rglob("run_*.json"))
    assert len(files) == len(MAIN_METHODS)
    for method in MAIN_METHODS:
        path = result_path(res, Job("synthetic", method, 1, "main", 0.99))
        rec = json.loads(path.read_text())
        assert set(rec) == SCHEMA, method
        assert rec["n_features_total"] == N_FEAT == len(rec["mask"]) == len(rec["feature_names"])
        assert set(rec["mask"]) <= {0, 1} and sum(rec["mask"]) == rec["n_selected"] >= 1
        assert set(rec["downstream"]) == {"xgb", "lr"}
        for m in rec["downstream"].values():
            assert set(m) == METRICS
        assert all(len(h) == 2 for h in rec["history"])
        if method in ("abhho", "bhho", "ga", "bpso", "bgwo", "bwoa", "bssa"):
            assert rec["n_evals"] == 60
        assert rec["history"][-1][1] == pytest.approx(rec["fitness"])
        imp = rec["improvements"]
        assert imp[0][0] == 1 and imp[-1][1] == pytest.approx(rec["fitness"])
        assert all(a[0] < b[0] and b[1] < a[1] for a, b in zip(imp, imp[1:]))


def test_config_hash_ignores_paths_and_workers(synthetic):
    h = config_hash(synthetic)
    other = dict(synthetic, data_dir="/elsewhere", results_dir="x", workers=7)
    assert config_hash(other) == h
    assert config_hash(dict(synthetic, budget=61)) != h


def test_write_atomic_uses_per_process_tmp(tmp_path, monkeypatch):
    seen = []
    orig = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append(str(a)), orig(a, b)))
    path = tmp_path / "a" / "run_01.json"
    write_atomic(path, {"x": 1})
    assert seen == [f"{path}.{os.getpid()}.tmp"]
    assert json.loads(path.read_text()) == {"x": 1} and not list(tmp_path.rglob("*.tmp"))


def test_cli_warms_cache_before_running(synthetic, tmp_path, monkeypatch):
    cfg_path = _write_cfg(synthetic, tmp_path)
    cache = tmp_path / "data" / "cache" / "synthetic.parquet"
    seen = []
    monkeypatch.setattr(run_mod, "run_jobs",
                        lambda jobs, *a, **k: (seen.append(cache.exists()), [])[1])
    main(["--config", str(cfg_path), "--block", "main", "--workers", "2"])
    assert seen == [True]


# --- worker-crash recovery (spawn pool). These functions are imported by the
# spawned workers from this module, so they must stay at module level.

def _fake_record(job, results_dir):
    write_atomic(result_path(results_dir, job),
                 {"dataset": job.dataset, "method": job.method, "run": job.run,
                  "block": job.block, "alpha": float(job.alpha)})


def _crash_once(job, cfg, results_dir):
    """Kill the worker the first time the "crash" job runs (marker file), then succeed."""
    marker = os.path.join(results_dir, "crashed")
    if job.method == "crash" and not os.path.exists(marker):
        open(marker, "w").close()
        os._exit(1)
    _fake_record(job, results_dir)


def _crash_always(job, cfg, results_dir):
    if job.method == "crash":
        os._exit(1)
    _fake_record(job, results_dir)


def _pool_jobs():
    return [Job("d", m, r, "main", 0.99) for m in ("crash", "ok") for r in (1, 2)]


def test_pool_rebuilds_after_worker_crash(tmp_path, capsys):
    jobs = _pool_jobs()
    failures = run_jobs(jobs, {}, 2, str(tmp_path), fn=_crash_once)
    assert failures == []
    assert (tmp_path / "crashed").exists()
    assert all(is_done(result_path(tmp_path, j), j) for j in jobs)
    assert "rebuilding (1/3)" in capsys.readouterr().err


def test_pool_gives_up_after_max_rebuilds(tmp_path, capsys):
    jobs = _pool_jobs()
    failures = dict(run_jobs(jobs, {}, 2, str(tmp_path), fn=_crash_always, max_rebuilds=1))
    crash = [j for j in jobs if j.method == "crash"]
    assert set(crash) <= set(failures)
    assert all("gave up after 1" in failures[j] for j in crash)
    err = capsys.readouterr().err
    assert "rebuilding (1/1)" in err and "giving up after 1" in err


# --- provenance gate, per-launch env snapshots, stall warning

def _hashed_record(tmp_path, cfg, **over):
    """Write a finished record for one job, stamped with the current provenance."""
    job = Job("synthetic", "all", 1, "main", 0.99)
    rec = {"dataset": "synthetic", "method": "all", "run": 1, "block": "main", "alpha": 0.99,
           "config_hash": config_hash(cfg), "git_hash": envinfo.git_hash(), **over}
    path = result_path(tmp_path / "results", job)
    write_atomic(path, rec)
    return path


def test_dirty_tree_refused(synthetic, tmp_path, monkeypatch, capsys):
    cfg_path = _write_cfg(synthetic, tmp_path)
    monkeypatch.setattr(envinfo, "git_dirty", lambda: True)
    with pytest.raises(SystemExit) as e:
        main(["--config", str(cfg_path), "--block", "main", "--workers", "1"])
    assert e.value.code == 2
    assert "--allow-dirty" in capsys.readouterr().err
    assert not list((tmp_path / "results").rglob("run_*.json"))


def test_mismatched_existing_record_refused(synthetic, tmp_path, capsys):
    cfg_path = _write_cfg(synthetic, tmp_path)
    cfg = load_config(cfg_path)
    for field in ("config_hash", "git_hash"):
        path = _hashed_record(tmp_path, cfg, **{field: "deadbeef"})
        with pytest.raises(SystemExit) as e:
            main(["--config", str(cfg_path), "--block", "main", "--workers", "1"])
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert str(path) in err and "deadbeef" in err, field


def test_matching_existing_record_accepted(synthetic, tmp_path):
    cfg_path = _write_cfg(synthetic, tmp_path)
    path = _hashed_record(tmp_path, load_config(cfg_path))
    (path.parent / "run_01.json.123.tmp").write_text("{garbage")  # ignored
    (path.parent / "run_02.json").write_text("{trunc")  # unparsable: skipped
    run_mod.check_provenance(tmp_path / "results", load_config(cfg_path), allow_dirty=False)


def test_allow_dirty_bypasses(synthetic, tmp_path, monkeypatch, capsys):
    cfg_path = _write_cfg(synthetic, tmp_path)
    _hashed_record(tmp_path, load_config(cfg_path), config_hash="old")
    monkeypatch.setattr(envinfo, "git_dirty", lambda: True)
    synthetic["budget"] = 10
    seen = []
    monkeypatch.setattr(run_mod, "run_jobs", lambda *a, **k: (seen.append(1), [])[1])
    assert main(["--config", str(cfg_path), "--block", "main", "--workers", "1",
                 "--allow-dirty"]) == 0
    assert seen == [1]
    assert "allow-dirty" in capsys.readouterr().err


def test_snapshot_not_overwritten(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    monkeypatch.setattr(envinfo, "_freeze", lambda: "pkg==1\n")
    times = iter([datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
                  datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc),
                  datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc)])
    monkeypatch.setattr(envinfo, "_utcnow", lambda: next(times))
    for _ in range(3):
        envinfo.snapshot(tmp_path)
    env = tmp_path / "env"
    assert sorted(p.name for p in env.glob("launch-*.json")) == [
        "launch-20260102T030405Z.json", "launch-20260102T030406Z-1.json",
        "launch-20260102T030406Z.json"]
    assert sorted(p.name for p in env.glob("requirements-*.txt")) == [
        "requirements-20260102T030405Z.txt", "requirements-20260102T030406Z-1.txt",
        "requirements-20260102T030406Z.txt"]
    assert "git_dirty" in json.loads((env / "launch-20260102T030405Z.json").read_text())


def _slow_job(job, cfg, results_dir):
    import time as _t
    _t.sleep(1.3)
    _fake_record(job, results_dir)


@pytest.mark.parametrize("workers", [1, 2])
def test_stall_warning(tmp_path, capsys, workers):
    jobs = [Job("dset", "slowm", 7, "main", 0.99)]
    failures = run_jobs(jobs, {}, workers, str(tmp_path), fn=_slow_job, stall_seconds=0.4)
    assert failures == []
    err = capsys.readouterr().err
    assert "no job completed" in err and "dset/slowm/7" in err
    # elapsed is measured from the last completion, so repeated warnings keep growing
    secs = [float(m) for m in re.findall(r"no job completed for [\d.]+ min \(([\d.]+)s\)", err)]
    assert len(secs) >= 2 and secs == sorted(secs) and secs[1] > secs[0]


# --- run_offset: the confirmatory study uses fresh runs 101..110 (fresh seeds) -------------

PINNED_HASHES = {  # config_hash before run_offset/enhancement_pairs existed: must not change
    "smoke": "655ac8ff151de5b55889a4f1cd8d5dcdda89991914b39474e923ca421b36f165",
    "pilot": "cb450bf58c378112c0ef65166fe5978adb09b22d91a35acbc3eabb66816bc2d1",
    "full": "49a6b9f87222b1ae1e784b496467a4d8f15334a259a94e1475caa0176a890be3",
    "dev": "ebd77c254a1c312faa7a16ad0086e36834f13da33202e2bfd1c42f0c5a9a87cf",
}


@pytest.mark.parametrize("name", sorted(PINNED_HASHES))
def test_existing_config_hashes_unchanged(name):
    assert config_hash(load_config(CONFIGS / f"{name}.yaml")) == PINNED_HASHES[name]


def test_run_offset_jobs_and_seeds(synthetic, tmp_path):
    cfg = load_config(CONFIGS / "confirm.yaml")
    jobs = build_jobs(cfg)
    assert len(jobs) == 6 * 15 * 10 == 900
    assert {j.run for j in jobs} == set(range(101, 111))
    assert {j.block for j in jobs} == {"main"}
    assert stable_seed("tan2018", 101) != stable_seed("tan2018", 1)
    assert (stable_seed("tan2018", "ga", 101) != stable_seed("tan2018", "ga", 1))
    # offset 0 is the old numbering; ablation uses the offset too, sweep uses sweep_runs
    base = load_config(CONFIGS / "full.yaml")
    assert {j.run for j in build_jobs(base)} == set(range(1, 21))
    both = dict(base, run_offset=100, runs=3, sweep_runs=2)
    by = {b: {j.run for j in build_jobs(both) if j.block == b} for b in run_mod.BLOCKS}
    assert by == {"main": {101, 102, 103}, "ablation": {101, 102, 103}, "sweep": {101, 102}}

    # a unit at run 101 writes run_101.json (no truncation of the 3-digit index), is_done sees it
    synthetic["run_offset"] = 100
    synthetic["budget"] = 60
    job = Job("synthetic", "ga", 101, "main", 0.99)
    path = result_path(tmp_path, job)
    assert path.name == "run_101.json"
    assert result_path(tmp_path, Job("synthetic", "ga", 7, "main", 0.99)).name == "run_07.json"
    assert not is_done(path, job)
    rec = run_unit(job, synthetic)
    assert rec["run"] == 101 and rec["seed_split"] == stable_seed("synthetic", 101)
    assert rec["seed_opt"] == stable_seed("synthetic", "ga", 101)
    write_atomic(path, rec)
    assert is_done(path, job)
    assert not is_done(path, Job("synthetic", "ga", 1, "main", 0.99))
    # the split differs from run 1's
    assert rec["test_idx_hash"] != run_unit(Job("synthetic", "ga", 1, "main", 0.99),
                                            synthetic)["test_idx_hash"]


def test_config_hash_changes_with_run_offset():
    cfg = load_config(CONFIGS / "full.yaml")
    assert config_hash(dict(cfg, run_offset=100)) != config_hash(cfg)
    assert config_hash(dict(cfg, run_offset=100)) == config_hash(dict(cfg, run_offset=100))
    assert config_hash(dict(cfg, run_offset=100)) != config_hash(dict(cfg, run_offset=200))


def test_enhancement_pairs_and_main_methods_not_hashed():
    cfg = load_config(CONFIGS / "confirm.yaml")
    assert config_hash(dict(cfg, enhancement_pairs=[])) == config_hash(cfg)
    assert config_hash(dict(cfg, main_methods=["ga"])) == config_hash(cfg)
