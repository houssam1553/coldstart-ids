"""Dataset diagnostics that decide whether the chronological protocol is meaningful.

Outputs (results/diagnostics/<dataset>/):
  timeline_hourly.csv / timeline.png : flows per hour by class, attack fraction, cut time
  duplicates.json                    : duplicate-group structure and label conflicts
  time_proxies.csv                   : |Spearman| of each model feature with start time
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import GID, ROW, feature_matrix, load_schema, read_columns, take_rows
from .split import MS_PER_HOUR
from .utils import make_rng, save_json


def run_diagnostics(conv_dir, out_dir, cfg: dict, dataset: str, t_cut: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = load_schema(conv_dir)
    tcol, label, attack = schema["time_cols"][0], schema["label"], schema["attack"]
    meta = read_columns(conv_dir, [ROW, GID, tcol, label, attack])
    meta = meta[meta[tcol] >= 0]
    t0 = int(meta[tcol].min())
    hour = ((meta[tcol] - t0) // MS_PER_HOUR).astype(np.int64)

    # ---- timeline ----
    tl = pd.crosstab(hour, meta[attack].astype(str))
    tl.index.name = "hour"
    tl["_total"] = tl.sum(axis=1)
    tl["_attack_frac"] = meta.groupby(hour)[label].mean()
    tl.to_csv(out_dir / "timeline_hourly.csv")
    first_last = meta.groupby(meta[attack].astype(str), observed=True)[tcol].agg(["min", "max", "count"])
    first_last["first_hour"] = (first_last["min"] - t0) / MS_PER_HOUR
    first_last["last_hour"] = (first_last["max"] - t0) / MS_PER_HOUR
    first_last.drop(columns=["min", "max"]).sort_values("first_hour").to_csv(out_dir / "class_first_last_seen.csv")
    _plot_timeline(tl, out_dir / "timeline.png", dataset,
                   None if t_cut is None else (t_cut - t0) / MS_PER_HOUR)

    # ---- duplicates ----
    gsize = meta.groupby(GID, sort=False).size()
    nlab = meta.groupby(GID, sort=False)[label].nunique()
    conflict = nlab[nlab > 1].index
    top = gsize.sort_values(ascending=False).head(15)
    sub = meta.loc[meta[GID].isin(top.index), [GID, attack]]
    top_cls = {g: d[attack].astype(str).value_counts().to_dict() for g, d in sub.groupby(GID)}
    dup = {
        "n_rows": int(len(meta)),
        "n_unique_feature_vectors": int(gsize.size),
        "frac_rows_that_are_repeats": float(1 - gsize.size / len(meta)),
        "rows_in_groups_size_gt_1": int(gsize[gsize > 1].sum()),
        "largest_groups": [{"size": int(s), "classes": top_cls.get(g, {})} for g, s in top.items()],
        "unique_vectors_by_class": meta.groupby(meta[attack].astype(str), observed=True)[GID].nunique().to_dict(),
        "rows_by_class": meta[attack].astype(str).value_counts().to_dict(),
        "label_conflicting_groups": int(conflict.size),
        "label_conflicting_rows": int(meta[GID].isin(conflict).sum()),
        "label_noise_minority_rows": _minority(meta, label),
    }
    save_json(dup, out_dir / "duplicates.json")

    # ---- time-proxy features (a feature that encodes time leaks like a timestamp) ----
    n_s = min(int(cfg["diagnostics"]["spearman_sample_rows"]), len(meta))
    rows = make_rng(cfg["project_seed"], "diag", dataset).choice(meta[ROW].to_numpy(), n_s, replace=False)
    feats = schema["model_features"]
    sample = take_rows(conv_dir, rows, [tcol, *feats])
    t_rank = sample[tcol].rank().to_numpy()
    X = pd.DataFrame(feature_matrix(sample, feats), columns=feats)
    rho = {}
    for c in feats:
        x = X[c]
        if x.nunique(dropna=True) < 2:
            rho[c] = 0.0
            continue
        ok = x.notna().to_numpy()
        rho[c] = float(np.corrcoef(x[ok].rank().to_numpy(), t_rank[ok])[0, 1])
    prox = pd.DataFrame({"feature": list(rho), "spearman_with_time": list(rho.values())})
    prox["abs"] = prox["spearman_with_time"].abs()
    prox = prox.sort_values("abs", ascending=False)
    prox.to_csv(out_dir / "time_proxies.csv", index=False)
    flagged = prox[prox["abs"] > cfg["diagnostics"]["time_proxy_threshold"]]["feature"].tolist()

    summary = {
        "dataset": dataset,
        "hours_spanned": int(hour.max()) + 1,
        "nonempty_hours": int(tl.shape[0]),
        "duplicate_summary": {k: dup[k] for k in ("n_rows", "n_unique_feature_vectors", "frac_rows_that_are_repeats", "label_conflicting_groups", "label_conflicting_rows", "label_noise_minority_rows")},
        "time_proxy_features": flagged,
        "top5_time_correlations": prox.head(5)[["feature", "spearman_with_time"]].to_dict("records"),
    }
    save_json(summary, out_dir / "summary.json")
    return summary


def _plot_timeline(tl: pd.DataFrame, path, dataset: str, cut_hour: float | None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cls = [c for c in tl.columns if not c.startswith("_")]
    top = tl[cls].sum().sort_values(ascending=False).index[:9].tolist()
    other = [c for c in cls if c not in top]
    data = tl[top].copy()
    if other:
        data["other"] = tl[other].sum(axis=1)
    full_index = np.arange(tl.index.min(), tl.index.max() + 1)
    data = data.reindex(full_index, fill_value=0)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.stackplot(data.index, data.T.to_numpy(), labels=data.columns, linewidth=0)
    a1.set_ylabel("flows / hour")
    a1.set_yscale("symlog")
    a1.legend(loc="upper left", fontsize=7, ncol=3, frameon=False)
    a1.set_title(f"{dataset}: traffic over time by class")
    frac = tl["_attack_frac"].reindex(full_index)
    a2.plot(frac.index, frac.to_numpy(), lw=1)
    a2.set_ylabel("attack frac")
    a2.set_xlabel("hours since first flow")
    a2.set_ylim(-0.02, 1.02)
    if cut_hour is not None:
        for a in (a1, a2):
            a.axvline(cut_hour, color="k", ls="--", lw=1)
        a1.text(cut_hour, a1.get_ylim()[1], " pool | test", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _minority(meta: pd.DataFrame, label: str) -> int:
    from .split import label_conflicts

    return label_conflicts(meta[GID].to_numpy(np.uint64), meta[label].to_numpy())[1]
