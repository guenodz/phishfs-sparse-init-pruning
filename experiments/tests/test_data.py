import numpy as np
import pandas as pd
import pytest

from phishfs.data import download, loaders, preprocess
from phishfs.data.preprocess import clean
from phishfs.data.registry import REGISTRY, DatasetSpec


def test_clean_removes_exact_duplicates_and_constants():
    X = pd.DataFrame({"a": [1, 1, 2, 3], "b": [5, 5, 5, 5], "c": [0, 0, 1, 1]})
    y = np.array([1, 1, 0, 0])
    Xc, yc, rep = clean(X, y)
    assert len(Xc) == 3 and "b" not in Xc and rep["n_dupes_removed"] == 1 and rep["dropped_constant"] == ["b"]
    assert len(yc) == 3 and rep["n_raw"] == 4


def test_clean_counts_conflicting_duplicates():  # same X, different y: keep both, count them
    X = pd.DataFrame({"a": [1, 1]})
    Xc, yc, rep = clean(X, np.array([0, 1]))
    assert rep["n_conflicting"] == 2 and len(Xc) == 2


def test_clean_rejects_non_numeric():
    with pytest.raises(TypeError):
        clean(pd.DataFrame({"a": ["x", "y"]}), np.array([0, 1]))


def _local_spec(tmp_path, sha):
    src = tmp_path / "src.csv"
    src.write_text("a,b\n1,2\n")
    return DatasetSpec(id="fx", url=src.as_uri(), filename="fx.csv", sha256=sha, member=None)


def test_sha_mismatch_raises(tmp_path, monkeypatch):
    spec = _local_spec(tmp_path, "00" * 32)
    monkeypatch.setitem(REGISTRY, "fx", spec)
    with pytest.raises(ValueError) as e:
        download.fetch("fx", tmp_path / "data")
    assert "00" * 32 in str(e.value) and download.sha256_file(tmp_path / "src.csv") in str(e.value)


def test_fetch_ok_and_prints_hash_when_none(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(REGISTRY, "fx", _local_spec(tmp_path, None))
    p = download.fetch("fx", tmp_path / "data")
    assert p == tmp_path / "data" / "raw" / "fx.csv" and p.exists()
    assert download.sha256_file(p) in capsys.readouterr().out
    # correct hash passes, and the existing file is reused
    good = download.sha256_file(p)
    monkeypatch.setitem(REGISTRY, "fx", _local_spec(tmp_path, good))
    assert download.fetch("fx", tmp_path / "data") == p


def test_unknown_dataset_raises(tmp_path):
    with pytest.raises(KeyError):
        download.fetch("nope", tmp_path)


def test_registry_shares_phiusiil_file():
    assert REGISTRY["phiusiil_nosim"].filename == REGISTRY["phiusiil"].filename
    assert set(REGISTRY) == {"phiusiil", "phiusiil_nosim", "uci_phish", "tan2018", "hannousse2021", "vrbancic2020",
                           "dev_spambase", "dev_ionosphere", "dev_musk"}


def test_arff_loader_decodes_nominal(tmp_path):
    arff = tmp_path / "t.arff"
    arff.write_text(
        "@relation t\n@attribute f1 {-1,0,1}\n@attribute f2 numeric\n@attribute Result {-1,1}\n@data\n1,2.5,-1\n0,3.5,1\n"
    )
    df = loaders.read_arff(arff)
    assert list(df.columns) == ["f1", "f2", "Result"]
    assert all(np.issubdtype(t, np.number) for t in df.dtypes)
    assert df["f1"].tolist() == [1, 0] and df["Result"].tolist() == [-1, 1]


def test_split_xy_label_rules():
    df = pd.DataFrame({"url": ["u1", "u2", "u3"], "x": [1, 2, 3], "status": ["phishing", "legitimate", "legitimate"]})
    X, y = loaders.split_xy(df, "status", lambda s: s == "phishing", ("url",))
    assert list(X.columns) == ["x"] and y.tolist() == [1, 0, 0]


def test_load_clean_memoizes_and_extensible(tmp_path, monkeypatch):
    calls = []

    def synth(data_dir):
        calls.append(1)
        X = pd.DataFrame({"a": [1, 1, 2, 3], "b": [5, 5, 5, 5], "c": [0, 0, 1, 1]})
        return X, np.array([1, 1, 0, 0])

    monkeypatch.setitem(loaders.LOADERS, "synthetic", synth)
    X1, y1 = preprocess.load_clean("synthetic", tmp_path)
    X2, y2 = preprocess.load_clean("synthetic", tmp_path)
    assert len(calls) == 1
    assert (tmp_path / "cache" / "synthetic.parquet").exists()
    assert X1.equals(X2) and np.array_equal(y1, y2) and len(X1) == 3 and list(X1.columns) == ["a", "c"]
    rep = preprocess.load_clean_report("synthetic", tmp_path)
    assert rep["n_dupes_removed"] == 1 and rep["dropped_constant"] == ["b"]


def test_load_clean_recomputes_on_stale_fingerprint(tmp_path, monkeypatch):
    calls = []

    def synth(data_dir):
        calls.append(1)
        return pd.DataFrame({"a": [1, 2, 3], "c": [0, 1, 0]}), np.array([1, 0, 0])

    monkeypatch.setitem(loaders.LOADERS, "synthetic", synth)
    preprocess.load_clean("synthetic", tmp_path)
    preprocess.load_clean("synthetic", tmp_path)
    assert len(calls) == 1  # fingerprint unchanged: cache hit
    monkeypatch.setattr(preprocess, "CLEAN_VERSION", preprocess.CLEAN_VERSION + 1)
    preprocess.load_clean("synthetic", tmp_path)
    assert len(calls) == 2  # fingerprint changed: recomputed
    preprocess.load_clean("synthetic", tmp_path)
    assert len(calls) == 2  # and re-cached under the new fingerprint


# --- development datasets (Task 10) -------------------------------------------------------

def _dev_zip(tmp_path, members: dict[str, str], name: str):
    import zipfile

    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as z:
        for k, v in members.items():
            z.writestr(k, v)
    return p


def _register(monkeypatch, ds, path, member):
    monkeypatch.setitem(REGISTRY, ds, DatasetSpec(ds, path.as_uri(), f"{ds}.zip", None, member))


def test_dev_registry_entries():
    for ds, uci in [("dev_spambase", 94), ("dev_ionosphere", 52), ("dev_musk", 75)]:
        spec = REGISTRY[ds]
        assert f"/static/public/{uci}/" in spec.url and spec.sha256 and len(spec.sha256) == 64
        assert ds in loaders.LOADERS and ds in loaders.DROPPED and ds in loaders.LABEL_RULES
    assert REGISTRY["dev_musk"].member.endswith(".Z")


def test_dev_spambase_loader_names_and_label(tmp_path, monkeypatch):
    names = "1, 0.    | classes\n\nword_a:   continuous.\nchar_freq_;: continuous.\nrun_len:    continuous.\n"
    data = "0.1,0,5,1\n0.2,1,6,0\n0.3,2,7,1\n"
    z = _dev_zip(tmp_path, {"spambase.data": data, "spambase.names": names}, "sb.zip")
    _register(monkeypatch, "dev_spambase", z, "spambase.data")
    X, y = loaders.load("dev_spambase", tmp_path / "data")
    assert list(X.columns) == ["word_a", "char_freq_;", "run_len"]
    assert list(y) == [1, 0, 1]  # last column: spam = 1


def test_dev_spambase_unparseable_names_fall_back(tmp_path, monkeypatch):
    z = _dev_zip(tmp_path, {"spambase.data": "0.1,0,1\n0.2,1,0\n", "spambase.names": "garbage\n"}, "sb.zip")
    _register(monkeypatch, "dev_spambase", z, "spambase.data")
    X, y = loaders.load("dev_spambase", tmp_path / "data")
    assert list(X.columns) == ["f0", "f1"] and list(y) == [1, 0]


def test_dev_ionosphere_loader_label(tmp_path, monkeypatch):
    data = "1,0,0.5,0.1,g\n1,0,-0.5,0.2,b\n1,0,0.3,0.3,g\n"
    z = _dev_zip(tmp_path, {"ionosphere.data": data}, "io.zip")
    _register(monkeypatch, "dev_ionosphere", z, "ionosphere.data")
    X, y = loaders.load("dev_ionosphere", tmp_path / "data")
    assert list(y) == [0, 1, 0]  # "b" = 1
    assert X.shape == (3, 4) and all(np.issubdtype(t, np.number) for t in X.dtypes)
    Xc, yc, rep = preprocess.clean(X, y)  # the constant first two columns are dropped by cleaning
    assert Xc.shape[1] == 2 and rep["dropped_constant"] == ["f0", "f1"]


def test_dev_musk_drops_name_columns_and_decodes_z(tmp_path, monkeypatch):
    rows = "MUSK-1,c_1+1,10,20,1\nNON-MUSK-2,c_2+1,11,21,0\n"
    z = _dev_zip(tmp_path, {"clean2.data.Z": "unused"}, "mu.zip")
    _register(monkeypatch, "dev_musk", z, "clean2.data.Z")
    monkeypatch.setattr(loaders, "_decompress_z", lambda raw: rows.encode())
    X, y = loaders.load("dev_musk", tmp_path / "data")
    assert X.shape == (2, 2) and list(y) == [1, 0]
    assert not any(c in X.columns for c in ("molecule_name", "conformation_name"))


def test_decompress_z_decodes_unix_compress_stream():
    # a minimal valid Unix compress stream: magic, 16-bit max, then codes 'a','b','c' (9-bit)
    stream = bytes.fromhex("1f9d9061c48c01")
    assert loaders._decompress_z(stream) == b"abc"
