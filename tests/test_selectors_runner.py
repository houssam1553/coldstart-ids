"""Selectors (all registered) and the experiment runner."""
import copy

import numpy as np
import pytest

from csids.selectors import SELECTORS, PoolView, get_selector
from csids.selectors.space import SelectorSpace


@pytest.fixture(scope="module")
def blobs():
    r = np.random.default_rng(0)
    X = np.vstack([r.normal(0, 1, (3000, 5)), r.normal(10, 1, (800, 5)), r.normal(-10, 1, (100, 5))]).astype(np.float32)
    lab = np.r_[np.zeros(3000), np.ones(800), np.full(100, 2)].astype(int)
    sp = SelectorSpace.fit(X, log1p=False)
    return PoolView(X=X, group_ids=np.arange(len(X), dtype=np.uint64), sizes=np.ones(len(X), int),
                    row_group=np.arange(len(X)), y_oracle=(lab > 0).astype(int), attack_oracle=lab.astype(str),
                    Z=sp.transform(X), space=sp), lab


@pytest.mark.parametrize("name", sorted(SELECTORS))
@pytest.mark.parametrize("budget", [1, 6, 30])
def test_budget_distinct_seeded(blobs, name, budget):
    pv, _ = blobs
    kw = {"pseudo_k": 3} if name == "probcover" else {}
    a = get_selector(name, **kw).select(pv, budget, np.random.default_rng(7))
    b = get_selector(name, **kw).select(pv, budget, np.random.default_rng(7))
    assert len(a) == budget == len(np.unique(a))
    assert a.min() >= 0 and a.max() < pv.n_groups
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["kmeans_centroids", "typiclust", "kcenter", "probcover", "stratified_oracle"])
def test_geometric_selectors_cover_all_blobs(blobs, name):
    pv, lab = blobs
    kw = {"pseudo_k": 3} if name == "probcover" else {}
    idx = get_selector(name, **kw).select(pv, 6, np.random.default_rng(1))
    assert set(lab[idx]) == {0, 1, 2}


def test_runner_end_to_end_and_resume(tmp_path):
    from pathlib import Path
    import subprocess, sys

    from csids.config import load_config
    from csids.data import convert_csv
    from csids.experiment import load_runs, run_experiment
    from csids.split import materialise_split

    root = Path(__file__).resolve().parents[1]
    csv = tmp_path / "s.csv"
    subprocess.run([sys.executable, str(root / "scripts/make_synthetic.py"), "--out", str(csv), "--rows", "20000"],
                   check=True, capture_output=True)
    cfg = load_config(root / "configs/synthetic.yaml")
    cfg = copy.deepcopy(cfg)
    for k in ("interim_dir", "processed_dir", "results_dir"):
        cfg["_paths"][k] = tmp_path / k
    cfg["split"].update(pool_max_rows=5000, test_max_rows=5000)
    convert_csv(csv, tmp_path / "interim_dir" / "synth", cfg, overwrite=True)
    materialise_split(tmp_path / "interim_dir" / "synth", tmp_path / "processed_dir" / "synth" / "full", cfg, "synth", "full")
    cfg["experiment"].update(variants=["full"], budgets=[10, 20], seeds=2, learners=["rf", "lr"],
                             strategies=["dedup_random", "typiclust", "margin"], oneclass=["knn_benign"])
    out = run_experiment(cfg)
    r1 = load_runs(out)
    n_expected = 3 * 2 * 2 * 2 * 2 + 2  # strategies x budgets x seeds x learners x tasks + oneclass seeds
    assert len(r1) == r1.run_key.nunique() == n_expected
    run_experiment(cfg)  # resume: nothing new
    assert len(load_runs(out)) == n_expected


def test_parse_variant():
    from csids.split import parse_variant

    assert parse_variant("classtemporal") == ("classtemporal", False, 0)
    assert parse_variant("classtemporal_keepdup") == ("classtemporal", True, 0)
    assert parse_variant("classtemporal_pool2") == ("classtemporal", False, 2)
    assert parse_variant("full_keepdup_pool1") == ("full", True, 1)


def test_oneclass_benign_cap(blobs):
    from csids.oneclass import fit_score

    pv, _ = blobs
    _, _, info = fit_score("knn_benign@100", pv, pv.X[:50], seed=0)
    assert info["n_fit"] == 100
