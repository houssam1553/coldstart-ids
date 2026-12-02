"""Protocol guarantees. Run: pytest -q  (uses the synthetic dataset, ~20 s)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csids.config import interim_dir, load_config
from csids.data import GID, convert_csv, take_rows
from csids.selectors import build_pool_view, get_selector
from csids.split import compute_split
from csids.utils import make_rng

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    csv = tmp / "SYNTH-NF-v3.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic.py"), "--out", str(csv), "--rows", "60000"],
                   check=True, capture_output=True)
    cfg = load_config(ROOT / "configs/synthetic.yaml")
    cfg["split"]["pool_max_rows"] = 20000
    cfg["split"]["test_max_rows"] = 20000
    conv = tmp / "conv"
    schema = convert_csv(csv, conv, cfg, overwrite=True)
    return cfg, conv, schema, csv


def test_identifiers_never_stored(env):
    cfg, conv, schema, _ = env
    cols = pd.read_parquet(next(conv.glob("part-*.parquet"))).columns
    for c in cfg["columns"]["identifiers"]:
        assert c not in cols
    for t in cfg["columns"]["time_cols"]:
        assert t not in schema["model_features"]


def test_gid_identifies_exact_duplicates(env):
    _, conv, schema, csv = env
    raw = pd.read_csv(csv)
    df = take_rows(conv, np.arange(len(raw)), [GID])
    raw_key = raw[schema["model_features"]].astype(float).round(10).astype(str).agg("|".join, axis=1)
    assert raw_key.nunique() == df[GID].nunique()


def test_hash_is_deterministic(env):
    cfg, conv, _, csv = env
    other = conv.parent / "conv2"
    convert_csv(csv, other, cfg, overwrite=True)
    a = take_rows(conv, np.arange(1000), [GID])[GID]
    b = take_rows(other, np.arange(1000), [GID])[GID]
    assert (a.to_numpy() == b.to_numpy()).all()


@pytest.mark.parametrize("variant", ["full", "arrival_6h"])
def test_split_chronology_and_no_crossing_groups(env, variant):
    cfg, conv, schema, _ = env
    res = compute_split(conv, cfg, "synth", variant)
    tcol = schema["time_cols"][0]
    pool = take_rows(conv, res["pool_rows"], [GID, tcol])
    test = take_rows(conv, res["test_rows"], [GID, tcol])
    assert pool[tcol].max() < test[tcol].min()
    assert not np.isin(test[GID], pool[GID]).any()
    assert np.intersect1d(res["pool_rows"], res["test_rows"]).size == 0


def test_test_set_identical_across_variants(env):
    cfg, conv, _, _ = env
    a = compute_split(conv, cfg, "synth", "full")["test_rows"]
    b = compute_split(conv, cfg, "synth", "arrival_6h")["test_rows"]
    assert np.array_equal(a, b)


def test_split_is_reproducible(env):
    cfg, conv, _, _ = env
    a, b = compute_split(conv, cfg, "synth", "full"), compute_split(conv, cfg, "synth", "full")
    assert np.array_equal(a["pool_rows"], b["pool_rows"])


@pytest.mark.parametrize("name", ["random", "dedup_random"])
def test_selectors_return_distinct_groups_and_are_seeded(env, name):
    cfg, conv, schema, _ = env
    res = compute_split(conv, cfg, "synth", "full")
    pool = take_rows(conv, res["pool_rows"])
    pv = build_pool_view(pool, schema["model_features"], schema["label"], schema["attack"], schema["time_cols"][0])
    sel = get_selector(name)
    for b in (10, 50, 200):
        idx = sel.select(pv, b, make_rng(1, name, b))
        assert len(idx) == b == len(np.unique(idx))
        assert np.array_equal(idx, sel.select(pv, b, make_rng(1, name, b)))


def test_classtemporal_every_class_both_sides_and_per_class_chronology(env):
    cfg, conv, schema, _ = env
    res = compute_split(conv, cfg, "synth", "classtemporal")
    tcol, attack = schema["time_cols"][0], schema["attack"]
    pool = take_rows(conv, res["pool_rows"], [GID, tcol, attack])
    test = take_rows(conv, res["test_rows"], [GID, tcol, attack])
    assert not np.isin(test[GID], pool[GID]).any()
    for c in pd.unique(pool[attack].astype(str)):
        t = test[test[attack].astype(str) == c]
        assert t.empty or pool.loc[pool[attack].astype(str) == c, tcol].max() < t[tcol].min()
    # the synthetic 'xss' class only exists late in time: a global cut misses it, this split must not
    assert "xss" in set(pool[attack].astype(str)) and "xss" in set(test[attack].astype(str))
    assert res["manifest"]["classes_in_test_absent_from_pool"] == []


def test_label_noise_minority_count():
    from csids.split import label_conflicts

    gid = np.array([1, 1, 1, 1, 2, 2, 3], dtype=np.uint64)
    y = np.array([1, 1, 1, 0, 0, 1, 0])
    groups, minority = label_conflicts(gid, y)
    assert set(groups.tolist()) == {1, 2} and minority == 2
