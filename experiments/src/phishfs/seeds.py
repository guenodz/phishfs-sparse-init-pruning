"""Deterministic, process-independent seeds (Python's hash() is salted per process)."""
from __future__ import annotations

import hashlib


def stable_seed(*parts) -> int:
    """First 4 bytes (big-endian) of SHA-256 of "|".join(map(str, parts)); in [0, 2**32)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big")
