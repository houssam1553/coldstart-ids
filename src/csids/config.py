"""Load the YAML config, resolve paths, and fingerprint it for manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = (Path.cwd() / path) if (Path.cwd() / path).exists() else PROJECT_ROOT / path
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_path"] = str(path)
    cfg["_config_hash"] = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True).encode()
    ).hexdigest()[:12]
    root = PROJECT_ROOT
    cfg["_paths"] = {k: (root / v) for k, v in cfg["paths"].items()}
    return cfg


def dataset_csv(cfg: dict, name: str) -> Path:
    if name not in cfg["datasets"]:
        raise KeyError(f"unknown dataset '{name}'. Known: {list(cfg['datasets'])}")
    return cfg["_paths"]["raw_dir"] / cfg["datasets"][name]["csv"]


def interim_dir(cfg: dict, name: str) -> Path:
    return cfg["_paths"]["interim_dir"] / name


def processed_dir(cfg: dict, name: str, variant: str) -> Path:
    return cfg["_paths"]["processed_dir"] / name / variant


def results_dir(cfg: dict, *parts: str) -> Path:
    p = cfg["_paths"]["results_dir"].joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
