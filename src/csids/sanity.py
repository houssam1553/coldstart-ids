"""Day-2 sanity check: how much do common protocol shortcuts inflate results?

Factorial design on a uniform sample of the dataset:
  split      : random 50/50  vs  chronological (cut at median start time)
  duplicates : kept          vs  group-aware (no feature-vector group on both sides)
  timestamps : excluded      vs  FLOW_START/END_MILLISECONDS added as features
  train size : few labels (e.g. 200 random rows)  vs  many (e.g. 50k)
  learner    : rf, xgb
x seeds. One row per run in results/sanity/<dataset>.csv.

Reading it: the gap between (random, kept, with-ts) and (chrono, group-aware, no-ts)
is the optimism of the usual protocol. If it is large, it is worth a short section
in the paper - it justifies every protocol choice that follows.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .data import GID, ROW, feature_matrix, load_schema, read_columns, take_rows
from .evaluation.metrics import binary_metrics
from .learners import fit_predict_proba
from .utils import Timer, derive_seed, make_rng


def _split_indices(df, tcol, split, dedup, rng):
    n = len(df)
    gid = df[GID].to_numpy()
    if split == "random":
        if dedup == "group":
            ug = np.unique(gid)
            side = rng.random(ug.size) < 0.5
            train = np.isin(gid, ug[side])
        else:
            train = np.zeros(n, bool)
            train[rng.permutation(n)[: n // 2]] = True
        test = ~train
    else:  # chrono
        ts = df[tcol].to_numpy()
        t_cut = np.sort(ts)[n // 2]
        train, test = ts < t_cut, ts >= t_cut
        if dedup == "group":
            test &= ~np.isin(gid, np.unique(gid[train]))
    return np.flatnonzero(train), np.flatnonzero(test)


def run_timestamp_inflation(conv_dir, cfg: dict, dataset: str) -> pd.DataFrame:
    schema = load_schema(conv_dir)
    sc = cfg["sanity"]
    tcols, label, attack = schema["time_cols"], schema["label"], schema["attack"]
    feats = schema["model_features"]
    feats_ts = feats + tcols

    all_rows = read_columns(conv_dir, [ROW, tcols[0]])
    all_rows = all_rows.loc[all_rows[tcols[0]] >= 0, ROW].to_numpy()
    n = min(int(sc["sample_rows"]), all_rows.size)
    rows = make_rng(cfg["project_seed"], "sanity-sample", dataset).choice(all_rows, n, replace=False)
    df = take_rows(conv_dir, rows, [GID, *tcols, *feats, label, attack])
    y = df[label].to_numpy().astype(int)
    X_by = {"no_ts": feature_matrix(df, feats), "with_ts": feature_matrix(df, feats_ts)}

    records = []
    grid = itertools.product(range(int(sc["seeds"])), ["random", "chrono"], ["kept", "group"])
    for seed, split, dedup in grid:
        r = make_rng(cfg["project_seed"], "sanity-split", dataset, split, dedup, seed)
        tr_all, te_all = _split_indices(df, tcols[0], split, dedup, r)
        if te_all.size > sc["test_max_rows"]:
            te_all = r.choice(te_all, int(sc["test_max_rows"]), replace=False)
        for n_train in sc["train_sizes"]:
            rt = make_rng(cfg["project_seed"], "sanity-train", dataset, split, dedup, seed, n_train)
            tr = rt.choice(tr_all, min(int(n_train), tr_all.size), replace=False)
            for fs, lname in itertools.product(["no_ts", "with_ts"], sc["learners"]):
                X = X_by[fs]
                with Timer() as tm:
                    p, info = fit_predict_proba(lname, X[tr], y[tr], X[te_all],
                                                derive_seed(cfg["project_seed"], "sanity-model", seed))
                rec = {"dataset": dataset, "seed": seed, "split": split, "duplicates": dedup,
                       "features": fs, "n_train": int(tr.size), "learner": lname,
                       "train_attack_frac": float(y[tr].mean()), "fit_seconds": round(tm.seconds, 2),
                       **info, **binary_metrics(y[te_all], p)}
                records.append(rec)
                print(f"[sanity] {dataset} s{seed} {split:6s} dup={dedup:5s} n={tr.size:6d} "
                      f"{fs:7s} {lname:3s} PR-AUC(att)={rec['pr_auc_attack']:.4f} "
                      f"PR-AUC(ben)={rec['pr_auc_benign']:.4f} R@1%={rec['recall_at_1pct_fpr']:.3f}", flush=True)
    return pd.DataFrame.from_records(records)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "n_train", "learner", "split", "duplicates", "features"]
    agg = res.groupby(keys)[["pr_auc_attack", "pr_auc_benign", "recall_at_1pct_fpr", "macro_f1"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def inflation_table(res: pd.DataFrame, metric: str = "pr_auc_attack") -> pd.DataFrame:
    """Mean metric per protocol cell, side by side, plus the gap 'usual - strict'."""
    m = res.groupby(["dataset", "n_train", "learner", "split", "duplicates", "features"])[metric].mean()
    t = m.unstack(["split", "duplicates", "features"])
    t.columns = ["/".join(c) for c in t.columns]
    usual, strict = "random/kept/with_ts", "chrono/group/no_ts"
    if usual in t and strict in t:
        t["gap_usual_minus_strict"] = t[usual] - t[strict]
    return t.reset_index()
