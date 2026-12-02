"""Seed-level paired statistics: each strategy vs a baseline (default dedup_random).

For each (dataset, variant, task, learner, budget, metric):
  d_s = metric(strategy, seed) - metric(baseline, seed)   paired on seed
  * Wilcoxon signed-rank, two-sided (zeros dropped; p = 1 if all d = 0)
  * mean and median paired difference, bootstrap 95% CI of the mean
  * matched-pairs rank-biserial r = (W+ - W-) / (W+ + W-)   in [-1, 1]
  * wins / ties / losses over seeds
Benjamini-Hochberg q-values within each (dataset, variant, task, metric) family,
over all strategies x budgets x learners tested.

With 10 seeds the smallest attainable two-sided Wilcoxon p is ~0.002; with 25 it is
far smaller. Report effect sizes alongside p - reviewers increasingly ask for them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

KEYS = ["dataset", "variant", "task", "learner", "budget"]


def rank_biserial(d: np.ndarray) -> float:
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def boot_ci(d: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    if d.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, (n_boot, d.size))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired_tests(runs: pd.DataFrame, metrics: list[str], baseline: str = "dedup_random") -> pd.DataFrame:
    rows = []
    r = runs[runs["strategy"] != "oneclass"]
    for key, g in r.groupby(KEYS):
        b = g[g["strategy"] == baseline].set_index("seed")
        if b.empty:
            continue
        for strat, gs in g[g["strategy"] != baseline].groupby("strategy"):
            s = gs.set_index("seed")
            common = s.index.intersection(b.index)
            for m in metrics:
                if m not in s or s[m].isna().all():
                    continue
                d = (s.loc[common, m] - b.loc[common, m]).dropna().to_numpy(float)
                if d.size == 0:
                    continue
                if np.all(d == 0):
                    p = 1.0
                else:
                    try:
                        p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
                    except ValueError:
                        p = 1.0
                lo, hi = boot_ci(d)
                rows.append({**dict(zip(KEYS, key)), "strategy": strat, "baseline": baseline, "metric": m,
                             "n_seeds": int(d.size), "strategy_mean": float(s.loc[common, m].mean()),
                             "baseline_mean": float(b.loc[common, m].mean()),
                             "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                             "ci95_lo": lo, "ci95_hi": hi, "rank_biserial": rank_biserial(d),
                             "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
                             "p_wilcoxon": p})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["q_bh"] = np.nan
    for _, idx in res.groupby(["dataset", "variant", "task", "metric"]).groups.items():
        res.loc[idx, "q_bh"] = multipletests(res.loc[idx, "p_wilcoxon"], method="fdr_bh")[1]
    return res.sort_values(["dataset", "variant", "task", "metric", "learner", "budget", "mean_diff"],
                           ascending=[True, True, True, True, True, True, False]).reset_index(drop=True)


def summary_table(runs: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean +- std per strategy x budget (the paper's main table)."""
    g = runs.groupby(["dataset", "variant", "task", "learner", "strategy", "budget"])[metrics]
    t = g.agg(["mean", "std", "count"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    return t.reset_index()


def crossover_budget(runs: pd.DataFrame, metric: str, detector: str = "knn_benign") -> pd.DataFrame:
    """Smallest budget at which each (strategy, learner) beats the one-class detector's mean.
    This answers RQ3 ('at what budget does supervision beat benign-only?')."""
    out = []
    oc = runs[(runs["strategy"] == "oneclass") & (runs["learner"] == detector)]
    sup = runs[(runs["strategy"] != "oneclass") & (runs["task"] == "binary")]
    for (ds, v), g in sup.groupby(["dataset", "variant"]):
        ref = oc[(oc["dataset"] == ds) & (oc["variant"] == v)][metric].mean()
        if np.isnan(ref):
            continue
        for (st, ln), h in g.groupby(["strategy", "learner"]):
            m = h.groupby("budget")[metric].mean().sort_index()
            beat = m[m > ref]
            out.append({"dataset": ds, "variant": v, "strategy": st, "learner": ln, "detector": detector,
                        "detector_mean": ref, "first_budget_beating_detector": int(beat.index[0]) if len(beat) else None})
    return pd.DataFrame(out)
