"""Figures: learning curves, paired gains vs dedup-random, class coverage of selected sets.

Colour follows the strategy, never its rank: the mapping below is fixed, so a figure
that omits a strategy does not repaint the others. dedup_random (the baseline) is
drawn in dark ink, the oracle in grey dashes, one-class detectors as grey dotted
horizontal references. Every strategy also has its own marker, so identity never
rests on colour alone (palette validated for colour-vision deficiency; three hues
are below 3:1 contrast on white, which the markers + legend + CSV tables cover).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STYLE = {
    "dedup_random":      {"color": "#3d3d3a", "marker": "o", "ls": "-",  "label": "dedup-random (baseline)"},
    "random":            {"color": "#2a78d6", "marker": "v", "ls": "-",  "label": "random (rows)"},
    "kmeans_centroids":  {"color": "#eb6834", "marker": "s", "ls": "-",  "label": "k-means centroids"},
    "typiclust":         {"color": "#1baf7a", "marker": "D", "ls": "-",  "label": "TypiClust"},
    "margin":            {"color": "#eda100", "marker": "^", "ls": "-",  "label": "margin uncertainty"},
    "kcenter":           {"color": "#e87ba4", "marker": "P", "ls": "-",  "label": "k-center"},
    "probcover":         {"color": "#008300", "marker": "X", "ls": "-",  "label": "ProbCover"},
    "stratified_oracle": {"color": "#9a9a95", "marker": "*", "ls": "--", "label": "class-uniform oracle"},
    "balanced_oracle":   {"color": "#9a9a95", "marker": "h", "ls": "--", "label": "balanced oracle (½ benign)"},
}
DETECTOR_LABEL = {"iforest_unlabelled": "IF (unlabelled)", "iforest_benign": "IF (benign)", "knn_benign": "kNN (benign)"}
INK, MUTED, GRID = "#1f1f1d", "#6b6b66", "#e6e6e3"


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return plt


def _ci(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0


def _style(st):
    return STYLE.get(st, {"color": MUTED, "marker": ".", "ls": ":", "label": st})


def learning_curve(runs: pd.DataFrame, ds: str, variant: str, learner: str, metric: str, path: Path,
                   task: str = "binary", ylabel: str | None = None):
    plt = _setup()
    r = runs[(runs.dataset == ds) & (runs.variant == variant) & (runs.task == task)]
    sup = r[(r.strategy != "oneclass") & (r.learner == learner)]
    if sup.empty or metric not in sup:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for st in [s for s in STYLE if s in set(sup.strategy)] + sorted(set(sup.strategy) - set(STYLE)):
        g = sup[sup.strategy == st].groupby("budget")[metric]
        m, e = g.mean(), g.apply(lambda s: _ci(s.to_numpy(float)))
        sty = _style(st)
        ax.errorbar(m.index, m.values, yerr=e.values, color=sty["color"], marker=sty["marker"], ls=sty["ls"],
                    capsize=2, elinewidth=1, label=sty["label"], zorder=3 if st == "dedup_random" else 2)
    oc = r[r.strategy == "oneclass"]
    if metric in oc:
        for det, g in oc.groupby("learner"):
            v = g[metric].mean()
            if np.isfinite(v):
                ax.axhline(v, color=MUTED, ls=":", lw=1.2, zorder=1)
                ax.annotate(DETECTOR_LABEL.get(det, det), (1.0, v), xycoords=("axes fraction", "data"),
                            xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    budgets = sorted(sup.budget.unique())
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("label budget (distinct flows labelled)")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(f"{ds} · {variant} · {learner}", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.18, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return path


def gain_plot(stats: pd.DataFrame, ds: str, variant: str, learner: str, metric: str, path: Path,
              min_gain: float = 0.02, task: str = "binary"):
    """Mean paired difference vs dedup-random with bootstrap 95% CI; shaded band = kill threshold."""
    plt = _setup()
    s = stats[(stats.dataset == ds) & (stats.variant == variant) & (stats.learner == learner)
              & (stats.metric == metric) & (stats.task == task)]
    if s.empty:
        return None
    strats = [x for x in STYLE if x in set(s.strategy)]
    budgets = sorted(s.budget.unique())
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.axhspan(-min_gain, min_gain, color=GRID, alpha=0.7, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=1)
    width = 0.8 / max(len(strats), 1)
    for i, st in enumerate(strats):
        g = s[s.strategy == st].set_index("budget").reindex(budgets)
        x = np.arange(len(budgets)) + (i - (len(strats) - 1) / 2) * width
        sty = _style(st)
        ax.errorbar(x, g.mean_diff, yerr=[g.mean_diff - g.ci95_lo, g.ci95_hi - g.mean_diff], fmt=sty["marker"],
                    color=sty["color"], capsize=2, elinewidth=1, label=sty["label"], ls="none")
        for xi, (q, md) in zip(x, zip(g.q_bh, g.mean_diff)):
            if q < 0.05:
                ax.annotate("*", (xi, md), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
    ax.set_xlabel("label budget")
    ax.set_ylabel(f"Δ {metric} vs dedup-random")
    ax.set_title(f"{ds} · {variant} · {learner}   (* q<0.05, grey band = ±{min_gain})", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return path


def coverage_plot(selections: pd.DataFrame, pool_attack_classes: int, ds: str, variant: str, path: Path):
    """How many distinct attack classes does each strategy put in front of the analyst?"""
    plt = _setup()
    s = selections[(selections.dataset == ds) & (selections.variant == variant)]
    if s.empty:
        return None
    s = s.drop_duplicates(["strategy", "budget", "seed"], keep="last")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for st in [x for x in STYLE if x in set(s.strategy)]:
        g = s[s.strategy == st].groupby("budget")["n_attack_classes_selected"]
        m, e = g.mean(), g.apply(lambda v: _ci(v.to_numpy(float)))
        sty = _style(st)
        ax.errorbar(m.index, m.values, yerr=e.values, color=sty["color"], marker=sty["marker"], ls=sty["ls"],
                    capsize=2, elinewidth=1, label=sty["label"])
    ax.axhline(pool_attack_classes, color=MUTED, ls=":", lw=1.2)
    ax.annotate("attack classes in pool", (1.0, pool_attack_classes), xycoords=("axes fraction", "data"),
                xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    budgets = sorted(s.budget.unique())
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("label budget")
    ax.set_ylabel("distinct attack classes labelled")
    ax.set_title(f"{ds} · {variant}: class coverage of the labelled set", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.3, 1.0))
    fig.savefig(path)
    plt.close(fig)
    return path
