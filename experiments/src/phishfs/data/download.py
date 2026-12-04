"""Download raw dataset files into data/raw/ and verify their SHA-256."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from phishfs.data.registry import REGISTRY

USER_AGENT = "Mozilla/5.0 (research-script)"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dataset_id: str, data_dir: str | Path) -> Path:
    """Return the path of the raw file, downloading it first if absent.

    The file's SHA-256 is checked against the registry; a mismatch raises
    ValueError. If the registry has no hash yet, the computed one is printed.
    """
    if dataset_id not in REGISTRY:
        raise KeyError(f"unknown dataset {dataset_id!r}; known: {sorted(REGISTRY)}")
    spec = REGISTRY[dataset_id]
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / spec.filename
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.replace(dest)
    actual = sha256_file(dest)
    if spec.sha256 is None:
        print(f"{dataset_id}: sha256 = {actual}  (paste into REGISTRY)")
    elif actual != spec.sha256:
        raise ValueError(
            f"{dataset_id}: sha256 mismatch for {dest}: expected {spec.sha256}, got {actual}"
        )
    return dest
