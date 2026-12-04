import numpy as np
import pytest

from phishfs.config import REPO_ROOT
from phishfs.data.loaders import load

pytestmark = pytest.mark.data
DATA = REPO_ROOT / "data"

EXPECTED = {  # id: (phishing, legitimate) raw counts
    "phiusiil": (100_945, 134_850),
    "uci_phish": (4_898, 6_157),
    "tan2018": (5_000, 5_000),
    "hannousse2021": (5_715, 5_715),
    "vrbancic2020": (30_647, 27_998),  # (phishing, legitimate); matches Vrbancic et al.
}


@pytest.mark.parametrize("ds", list(EXPECTED))
def test_raw_counts_and_numeric(ds):
    X, y = load(ds, DATA)
    assert (int((y == 1).sum()), int((y == 0).sum())) == EXPECTED[ds]
    assert set(np.unique(y)) == {0, 1}
    assert all(np.issubdtype(t, np.number) for t in X.dtypes)
    assert len(X) == len(y)


def test_phiusiil_nosim_drops_similarity():
    assert "URLSimilarityIndex" in load("phiusiil", DATA)[0]
    assert "URLSimilarityIndex" not in load("phiusiil_nosim", DATA)[0]


DEV_EXPECTED = {  # id: (positive, negative) raw counts (global constraints)
    "dev_spambase": (1_813, 2_788),
    "dev_ionosphere": (126, 225),
    "dev_musk": (1_017, 5_581),
}


@pytest.mark.parametrize("ds", list(DEV_EXPECTED))
def test_dev_raw_counts_and_numeric(ds):
    X, y = load(ds, DATA)
    assert (int((y == 1).sum()), int((y == 0).sum())) == DEV_EXPECTED[ds]
    assert all(np.issubdtype(t, np.number) for t in X.dtypes) and len(X) == len(y)


def test_dev_feature_counts_and_musk_names_dropped():
    assert load("dev_spambase", DATA)[0].shape[1] == 57
    assert load("dev_ionosphere", DATA)[0].shape[1] == 34
    Xm = load("dev_musk", DATA)[0]
    assert Xm.shape[1] == 166 and "molecule_name" not in Xm and "conformation_name" not in Xm
    assert not Xm.columns.str.contains("name").any()


def test_dev_spambase_names_parsed():
    cols = list(load("dev_spambase", DATA)[0].columns)
    assert cols[0] == "word_freq_make" and cols[-1] == "capital_run_length_total"


def test_dev_clean_runs():
    from phishfs.data.preprocess import load_clean

    for ds in DEV_EXPECTED:
        X, y = load_clean(ds, DATA)
        assert len(X) == len(y) > 0 and set(np.unique(y)) == {0, 1}
