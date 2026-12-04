"""Per-dataset loaders returning (X, y) with y: 0 = legitimate, 1 = phishing.

LOADERS maps dataset id -> callable(data_dir) -> (X, y). load() dispatches
through it, so tests and extensions can register extra datasets.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.io import arff

from phishfs.data.download import fetch
from phishfs.data.registry import REGISTRY


def read_arff(source) -> pd.DataFrame:
    """Read an ARFF file; nominal (bytes) columns are decoded and cast to float."""
    data, _meta = arff.loadarff(source)
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            decoded = df[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
            df[col] = pd.to_numeric(decoded).astype(float)
    return df


def split_xy(
    df: pd.DataFrame, label_col: str, is_phish: Callable[[pd.Series], pd.Series], drop: tuple[str, ...] = ()
) -> tuple[pd.DataFrame, np.ndarray]:
    """Split a raw frame into features and a 0/1 label (1 = phishing)."""
    y = is_phish(df[label_col]).to_numpy().astype(int)
    X = df.drop(columns=[label_col, *drop]).reset_index(drop=True)
    return X, y


def _raw_frame(dataset_id: str, data_dir) -> pd.DataFrame:
    spec = REGISTRY[dataset_id]
    path = fetch(dataset_id, data_dir)
    if spec.member is not None:
        with zipfile.ZipFile(path) as z:
            raw = z.read(spec.member)
        if spec.member.endswith(".arff"):
            return read_arff(io.StringIO(raw.decode("utf-8")))
        return pd.read_csv(io.BytesIO(raw))
    if path.suffix == ".arff":
        return read_arff(path)
    return pd.read_csv(path)


_PHIUSIIL_DROP = ("FILENAME", "URL", "Domain", "TLD", "Title")

# Columns dropped (besides the label) and the rule giving y = 1, for documentation.
DROPPED: dict[str, tuple[str, ...]] = {
    "phiusiil": _PHIUSIIL_DROP,
    "phiusiil_nosim": (*_PHIUSIIL_DROP, "URLSimilarityIndex"),
    "uci_phish": (),
    "tan2018": (),
    "hannousse2021": ("url",),
    "vrbancic2020": (),
    "dev_spambase": (),
    "dev_ionosphere": (),
    "dev_musk": ("molecule_name", "conformation_name"),
}
LABEL_RULES: dict[str, str] = {
    "phiusiil": "label == 0",
    "phiusiil_nosim": "label == 0",
    "uci_phish": "Result == -1",
    "tan2018": "CLASS_LABEL == 1",
    "hannousse2021": 'status == "phishing"',
    "vrbancic2020": "phishing == 1",
    "dev_spambase": "is_spam == 1",
    "dev_ionosphere": 'class == "b"',
    "dev_musk": "class == 1 (musk)",
}


def _load_phiusiil(data_dir):
    # In PhiUSIIL, label == 1 is legitimate and label == 0 is phishing.
    return split_xy(_raw_frame("phiusiil", data_dir), "label", lambda s: s == 0, DROPPED["phiusiil"])


def _load_phiusiil_nosim(data_dir):
    return split_xy(
        _raw_frame("phiusiil_nosim", data_dir), "label", lambda s: s == 0, DROPPED["phiusiil_nosim"]
    )


def _load_uci_phish(data_dir):
    return split_xy(_raw_frame("uci_phish", data_dir), "Result", lambda s: s == -1)


def _load_tan2018(data_dir):
    # The Mendeley ARFF has no `id` column (48 features + CLASS_LABEL), so nothing to drop.
    return split_xy(_raw_frame("tan2018", data_dir), "CLASS_LABEL", lambda s: s == 1)


def _load_hannousse2021(data_dir):
    return split_xy(_raw_frame("hannousse2021", data_dir), "status", lambda s: s == "phishing", DROPPED["hannousse2021"])


def _load_vrbancic2020(data_dir):
    return split_xy(_raw_frame("vrbancic2020", data_dir), "phishing", lambda s: s == 1)


def _decompress_z(raw: bytes) -> bytes:
    """Decode a Unix ``compress`` (.Z, LZW) stream; needs the pure-Python ``unlzw3`` package."""
    import unlzw3

    return unlzw3.unlzw(raw)


def _zip_member(dataset_id: str, data_dir) -> bytes:
    spec = REGISTRY[dataset_id]
    with zipfile.ZipFile(fetch(dataset_id, data_dir)) as z:
        return z.read(spec.member)


def _spambase_names(data_dir) -> list[str]:
    """Feature names from ``spambase.names`` ("name: continuous."); [] if unparseable."""
    with zipfile.ZipFile(fetch("dev_spambase", data_dir)) as z:
        if "spambase.names" not in z.namelist():
            return []
        text = z.read("spambase.names").decode("utf-8", errors="replace")
    names = re.findall(r"^(\S+):\s+continuous\.\s*$", text, flags=re.MULTILINE)
    return names if len(set(names)) == len(names) else []


def _load_dev_spambase(data_dir):
    df = pd.read_csv(io.BytesIO(_zip_member("dev_spambase", data_dir)), header=None)
    names = _spambase_names(data_dir)
    if len(names) != df.shape[1] - 1:  # names missing or not one per feature: generic names
        names = [f"f{i}" for i in range(df.shape[1] - 1)]
    df.columns = [*names, "is_spam"]
    return split_xy(df, "is_spam", lambda s: s == 1)


def _load_dev_ionosphere(data_dir):
    df = pd.read_csv(io.BytesIO(_zip_member("dev_ionosphere", data_dir)), header=None)
    df.columns = [*[f"f{i}" for i in range(df.shape[1] - 1)], "class"]
    return split_xy(df, "class", lambda s: s == "b")


def _load_dev_musk(data_dir):
    raw = _decompress_z(_zip_member("dev_musk", data_dir))
    df = pd.read_csv(io.BytesIO(raw), header=None)
    df.columns = ["molecule_name", "conformation_name",
                  *[f"f{i}" for i in range(df.shape[1] - 3)], "class"]
    X, y = split_xy(df, "class", lambda s: s == 1, DROPPED["dev_musk"])
    return X.copy(), y  # consolidate the blocks left by drop(): clean() would warn on 166 columns


LOADERS: dict[str, Callable[[Path], tuple[pd.DataFrame, np.ndarray]]] = {
    "phiusiil": _load_phiusiil,
    "phiusiil_nosim": _load_phiusiil_nosim,
    "uci_phish": _load_uci_phish,
    "tan2018": _load_tan2018,
    "hannousse2021": _load_hannousse2021,
    "vrbancic2020": _load_vrbancic2020,
    "dev_spambase": _load_dev_spambase,
    "dev_ionosphere": _load_dev_ionosphere,
    "dev_musk": _load_dev_musk,
}


def load(dataset_id: str, data_dir) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the raw (uncleaned) features and 0/1 labels (1 = phishing)."""
    if dataset_id not in LOADERS:
        raise KeyError(f"unknown dataset {dataset_id!r}; known: {sorted(LOADERS)}")
    return LOADERS[dataset_id](Path(data_dir))
