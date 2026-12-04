"""Environment snapshot written next to the results: packages, platform, CPU, git hash."""
from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from phishfs.config import REPO_ROOT


def _run(cmd: list[str], cwd=None) -> str | None:
    """stdout of cmd, or None if it is missing, fails or times out."""
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                             timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


@functools.lru_cache(maxsize=1)
def git_hash() -> str | None:
    out = _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    return out.strip() if out else None


# The pipeline's own outputs; they appear as untracked while a run is in progress.
_OUTPUT_PREFIXES = ("experiments/results",)


@functools.lru_cache(maxsize=1)
def git_dirty() -> bool | None:
    """True if tracked or untracked files differ from HEAD (results dirs ignored)."""
    out = _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=REPO_ROOT)
    if out is None:
        return None
    paths = [line[3:].strip().strip('"') for line in out.splitlines() if line.strip()]
    return any(not p.startswith(_OUTPUT_PREFIXES) for p in paths)


def _freeze() -> str:
    out = _run(["uv", "pip", "freeze", "--python", sys.executable])
    if out:
        return out
    dists = sorted(f"{d.metadata['Name']}=={d.version}"
                   for d in importlib.metadata.distributions())
    return "\n".join(dists) + "\n"


def _cpu() -> str:
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out.strip()
    return platform.processor() or platform.machine()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def snapshot(results_dir) -> Path:
    """Write env/launch-<UTC stamp>.json and env/requirements-<stamp>.txt; return the env dir.

    One pair per launch; an existing pair is never overwritten (a -1, -2, ... suffix is
    appended to the stamp on a collision), so every launch of a resumed run stays on record.
    """
    env = Path(results_dir) / "env"
    env.mkdir(parents=True, exist_ok=True)
    stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
    unique, n = stamp, 0
    while (env / f"launch-{unique}.json").exists() or (env / f"requirements-{unique}.txt").exists():
        n += 1
        unique = f"{stamp}-{n}"
    (env / f"requirements-{unique}.txt").write_text(_freeze())
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "git_hash": git_hash(),
        "git_dirty": git_dirty(),
    }
    (env / f"launch-{unique}.json").write_text(json.dumps(info, indent=2))
    return env
