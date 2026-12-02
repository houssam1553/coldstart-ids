"""Chronological, duplicate-aware pool/test split.

Protocol (one split per dataset and variant, fixed across all selection seeds):
  1. Order all flows by FLOW_START_MILLISECONDS (ties broken by CSV order).
  2. Cut at the time t_cut where `pool_fraction` of the flows have started.
     pool half = start < t_cut,  test half = start >= t_cut.
     Cutting on a time value (not a row index) means flows with the same timestamp
     never straddle the cut.
  3. Variant 'full'          : pool region = whole pool half.
     Variant 'arrival_<W>h'  : pool region = first W hours of the pool half.
  4. Duplicate groups: any test flow whose feature vector (`_gid`) occurs anywhere in
     the pool HALF is removed from the test set (policy drop_from_test). Using the
     whole pool half for every variant keeps the test set identical across variants.
  5. Pool region and test set are uniformly subsampled (row-level, so duplication
     structure and the time span are preserved).

Everything is written to data/processed/<dataset>/<variant>/{pool,test}.parquet with a
manifest.json describing counts, class presence and duplicate statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import GID, ROW, load_schema, read_columns, take_rows
from .utils import env_info, git_commit, make_rng, save_json

MS_PER_HOUR = 3_600_000


CLASS_TEMPORAL = "classtemporal"


def variant_names(cfg: dict) -> list[str]:
    names = ["full"] + [f"arrival_{int(w)}h" for w in cfg["split"].get("arrival_windows_hours") or []]
    return names + list(cfg["split"].get("extra_variants") or [])


def parse_variant(variant: str) -> tuple[str, bool, int]:
    """'<base>[_keepdup][_pool<k>]' -> (base, keep_duplicates, pool_draw).
    _keepdup : test duplicates of pool vectors are kept (ablation: realistic traffic mix)
    _pool<k> : a different uniform draw of the pool (robustness: pool resampling)"""
    base, keep, draw = variant, False, 0
    if "_pool" in base:
        base, k = base.rsplit("_pool", 1)
        draw = int(k)
    if base.endswith("_keepdup"):
        base, keep = base[: -len("_keepdup")], True
    return base, keep, draw


def _window_hours(variant: str) -> float | None:
    variant = parse_variant(variant)[0]
    if variant in ("full", CLASS_TEMPORAL):
        return None
    if variant.startswith("arrival_") and variant.endswith("h"):
        return float(variant[len("arrival_"):-1])
    raise ValueError(f"unknown variant '{variant}'")


def compute_split(conv_dir, cfg: dict, dataset: str, variant: str = "full") -> dict:
    """Return row indices + manifest for one split. Does not load feature columns."""
    schema = load_schema(conv_dir)
    sc = cfg["split"]
    tcol = schema["time_cols"][0]
    label, attack = schema["label"], schema["attack"]
    meta = read_columns(conv_dir, [ROW, GID, tcol, label, attack])

    ts = meta[tcol].to_numpy(np.int64)
    gid = meta[GID].to_numpy(np.uint64)
    rows = meta[ROW].to_numpy(np.int64)
    n = len(meta)

    bad_ts = ts < 0
    if bad_ts.any():
        print(f"[split] {bad_ts.sum():,} rows with missing timestamp are excluded")
    valid = ~bad_ts

    order = np.lexsort((rows[valid], ts[valid]))
    ts_sorted = ts[valid][order]
    k = int(len(ts_sorted) * float(sc["pool_fraction"]))
    t_cut = int(ts_sorted[k])
    t_min = int(ts_sorted[0])
    if t_cut <= t_min:
        raise RuntimeError("degenerate split: more than pool_fraction of flows share the first timestamp")

    pool_half = valid & (ts < t_cut)
    test_half = valid & (ts >= t_cut)
    class_cuts = None
    base, keep_dups, pool_draw = parse_variant(variant)
    if base == CLASS_TEMPORAL:
        # Class-stratified temporal split: each class (benign included) is cut at the time
        # where `pool_fraction` of ITS flows have started. Within a class nothing from the
        # future enters the pool, and every class exists on both sides. Use it when attacks
        # were run as consecutive campaigns (ToN-IoT), where a global cut leaves most test
        # classes absent from the pool.
        att_all = meta[attack].astype(str).to_numpy()
        pool_half = np.zeros(n, dtype=bool)
        class_cuts = {}
        for c in np.unique(att_all):
            mc = valid & (att_all == c)
            tc = np.sort(ts[mc])
            cut_c = int(tc[min(int(len(tc) * float(sc["pool_fraction"])), len(tc) - 1)])
            if cut_c <= tc[0]:  # degenerate: most of the class shares its first timestamp
                cut_c = int(tc[0]) + 1
            class_cuts[c] = cut_c
            pool_half |= mc & (ts < cut_c)
        test_half = valid & ~pool_half

    w = _window_hours(variant)
    region = pool_half.copy()
    if w is not None:
        region &= ts < t_min + int(w * MS_PER_HOUR)
        if not region.any():
            raise RuntimeError(f"arrival window {w}h contains no flows")

    # Duplicate groups crossing the cut (always checked against the whole pool half).
    pool_half_gids = np.unique(gid[pool_half])
    test_is_dup = test_half & np.isin(gid, pool_half_gids)
    policy = "keep" if keep_dups else sc["cross_split_duplicates"]
    if policy == "drop_from_test":
        test_mask = test_half & ~test_is_dup
    elif policy == "keep":
        test_mask = test_half
    else:
        raise ValueError(f"unknown cross_split_duplicates policy '{policy}'")

    seed_key = (cfg["project_seed"], sc["split_seed_key"], dataset)
    pool_candidates = rows[region]
    n_pool = min(int(sc["pool_max_rows"]), len(pool_candidates))
    # same pool as the base variant for _keepdup (only the test set changes); a new draw for _pool<k>
    pool_key = (base,) if pool_draw == 0 else (base, "pool-draw", pool_draw)
    pool_rows = np.sort(make_rng(*seed_key, *pool_key, "pool").choice(pool_candidates, n_pool, replace=False))
    test_candidates = rows[test_mask]
    n_test = min(int(sc["test_max_rows"]), len(test_candidates))
    # test draw does not depend on the variant -> identical test set for all variants
    test_key = CLASS_TEMPORAL if base == CLASS_TEMPORAL else "test"
    test_rows = np.sort(make_rng(*seed_key, test_key).choice(test_candidates, n_test, replace=False))

    # ---------- statistics for the manifest ----------
    m = meta.set_index(ROW)
    att = meta[attack].astype(str).to_numpy()
    lab = meta[label].to_numpy()

    def class_table(mask):
        return pd.Series(att[mask]).value_counts().to_dict()

    pool_sub = m.loc[pool_rows]
    test_sub = m.loc[test_rows]
    classes = sorted(set(att))
    presence = []
    pool_region_counts = class_table(region)
    test_region_counts = class_table(test_half)
    test_after_dedup = class_table(test_mask)
    pool_sub_counts = pool_sub[attack].astype(str).value_counts().to_dict()
    pool_sub_groups = pool_sub.groupby(pool_sub[attack].astype(str), observed=True)[GID].nunique().to_dict()
    test_sub_counts = test_sub[attack].astype(str).value_counts().to_dict()
    dup_by_class = class_table(test_is_dup)
    for c in classes:
        presence.append({
            "class": c,
            "pool_region_rows": int(pool_region_counts.get(c, 0)),
            "pool_rows": int(pool_sub_counts.get(c, 0)),
            "pool_groups": int(pool_sub_groups.get(c, 0)),
            "test_half_rows": int(test_region_counts.get(c, 0)),
            "test_half_dup_of_pool": int(dup_by_class.get(c, 0)),
            "test_rows_after_dedup": int(test_after_dedup.get(c, 0)),
            "test_rows": int(test_sub_counts.get(c, 0)),
        })

    conflict_gids, minority_rows = label_conflicts(gid, lab)

    manifest = {
        "dataset": dataset,
        "variant": variant,
        "config_hash": cfg["_config_hash"],
        "git_commit": git_commit(),
        "env": env_info(),
        "time_col": tcol,
        "t_min": t_min,
        "t_cut": t_cut,
        "t_max": int(ts_sorted[-1]),
        "pool_window_hours": w,
        "policy_cross_split_duplicates": policy,
        "n_rows_total": n,
        "n_rows_bad_timestamp": int(bad_ts.sum()),
        "pool_half_rows": int(pool_half.sum()),
        "pool_region_rows": int(region.sum()),
        "pool_region_unique_groups": int(np.unique(gid[region]).size),
        "pool_rows": int(n_pool),
        "pool_unique_groups": int(pool_sub[GID].nunique()),
        "pool_attack_fraction": float((pool_sub[label] == 1).mean()),
        "test_half_rows": int(test_half.sum()),
        "test_half_rows_dup_of_pool_half": int(test_is_dup.sum()),
        "test_half_frac_dup_of_pool_half": float(test_is_dup.sum() / max(test_half.sum(), 1)),
        "test_rows": int(n_test),
        "test_attack_fraction": float((test_sub[label] == 1).mean()),
        "label_conflicting_groups": int(conflict_gids.size),
        "label_conflicting_rows": int(np.isin(gid, conflict_gids).sum()),
        "label_noise_minority_rows": int(minority_rows),
        "label_noise_minority_frac": float(minority_rows / max(n, 1)),
        "class_cuts": class_cuts,
        "classes_in_test_absent_from_pool": [p["class"] for p in presence if p["test_rows"] > 0 and p["pool_rows"] == 0],
        "classes_in_pool_absent_from_test": [p["class"] for p in presence if p["pool_rows"] > 0 and p["test_rows"] == 0],
        "class_presence": presence,
    }
    return {"pool_rows": pool_rows, "test_rows": test_rows, "manifest": manifest, "schema": schema}


def label_conflicts(gid: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, int]:
    """Groups whose identical feature vector carries both labels, and the number of
    'minority' rows in them (rows whose label disagrees with their group's majority).
    The minority count is the real irreducible label noise; the number of rows that
    merely sit in a conflicting group overstates it badly (a 1.6M-flow ddos vector with
    33 benign flows counts 33, not 1.6M)."""
    g = pd.DataFrame({"g": gid, "y": lab.astype(np.int8)})
    ct = g.groupby(["g", "y"]).size().unstack(fill_value=0)
    if ct.shape[1] < 2:
        return np.array([], dtype=np.uint64), 0
    both = (ct > 0).sum(axis=1) > 1
    minority = int(ct[both].min(axis=1).sum())
    return ct.index[both].to_numpy(np.uint64), minority


def materialise_split(conv_dir, out_dir, cfg: dict, dataset: str, variant: str = "full") -> dict:
    """Compute the split, fetch the selected rows (all stored columns) and write them."""
    res = compute_split(conv_dir, cfg, dataset, variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = take_rows(conv_dir, res["pool_rows"])
    test = take_rows(conv_dir, res["test_rows"])
    tcol, attack = res["schema"]["time_cols"][0], res["schema"]["attack"]
    if parse_variant(variant)[0] == CLASS_TEMPORAL:
        for c, gp in pool.groupby(pool[attack].astype(str)):
            gt = test[test[attack].astype(str) == c]
            assert gt.empty or gp[tcol].max() < gt[tcol].min(), f"chronology violated for class {c}"
    else:
        assert pool[tcol].max() < test[tcol].min(), "chronology violated"
    if res["manifest"]["policy_cross_split_duplicates"] == "drop_from_test":
        assert not np.isin(test[GID].to_numpy(), pool[GID].to_numpy()).any(), "duplicate group crosses split"
    pool.to_parquet(out_dir / "pool.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    save_json(res["manifest"], out_dir / "manifest.json")
    return res["manifest"]


def load_split(proc_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from .utils import load_json

    return (
        pd.read_parquet(proc_dir / "pool.parquet"),
        pd.read_parquet(proc_dir / "test.parquet"),
        load_json(proc_dir / "manifest.json"),
    )
