"""Seeding, provenance and small I/O helpers.

Reproducibility rule for the whole project: never call np.random.* globally and never
reuse a seed by position. Every random draw gets its own Generator built from the
master seed plus string keys, e.g. rng(cfg, "select", dataset, strategy, budget, seed).
Adding a new strategy or budget therefore never changes the draws of existing ones.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def derive_seed(*keys: Any) -> int:
    """Stable 32-bit seed from any sequence of keys (independent of Python's hash randomisation)."""
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:4], "little")


def make_rng(*keys: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(*keys))


def git_commit(root: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "pyarrow", "sklearn", "xgboost", "scipy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
