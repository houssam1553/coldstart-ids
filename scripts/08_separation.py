"""Reviewer round 2: does class separation in the selector space explain where TypiClust fails?

For every dataset x protocol, on the grouped pool in the selector space (labels used only to
measure, never to select):
  minority_share      : share of groups in the rarer class
  knn_purity_minority : mean share of same-class groups among the 20 nearest neighbours of
                        (up to 5,000 sampled) minority-class groups
  knn_purity_attack   : same, for attack groups
  per k-means run (k = 10 and 20, 10 seeds):
    minority_in_own_clusters : share of minority groups lying in clusters where the minority is the majority
    n_minority_clusters      : number of such clusters
    typical_is_minority      : number of clusters whose densest point (TypiClust pick) is minority
    centroid_is_minority     : number of clusters whose centroid-nearest point is minority

    python scripts/08_separation.py --config configs/full.yaml
"""
import argparse
import json

import numpy as np
from sklearn.neighbors import NearestNeighbors

from csids.config import load_config, processed_dir, interim_dir, results_dir
from csids.data import load_schema
from csids.selectors import build_pool_view
from csids.selectors.clustering import TypiClust, _kmeans
from csids.selectors.space import sq_dists_to
from csids.split import load_split


def knn_purity(Z, y, cls, rng, k=20, cap=5000):
    idx = np.flatnonzero(y == cls)
    if idx.size == 0:
        return float("nan")
    if idx.size > cap:
        idx = rng.choice(idx, cap, replace=False)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    _, nb = nn.kneighbors(Z[idx])
    return float((y[nb[:, 1:]] == cls).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--datasets", nargs="+", default=["nf_ton_iot_v3", "nf_unsw_nb15_v3", "nf_bot_iot_v3", "nf_cse_cic_ids2018_v3"])
    ap.add_argument("--variants", nargs="+", default=["full", "classtemporal", "arrival_6h", "arrival_24h"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    ec = cfg["experiment"]
    out = results_dir(cfg, "separation")
    tc = TypiClust(**(ec.get("selector_params") or {}).get("typiclust", {}))
    rows = []
    for ds in a.datasets:
        schema = load_schema(interim_dir(cfg, ds))
        feats, label, attack, tcol = schema["model_features"], schema["label"], schema["attack"], schema["time_cols"][0]
        for v in a.variants:
            pool, _, _ = load_split(processed_dir(cfg, ds, v))
            pv = build_pool_view(pool, feats, label, attack, tcol, ec.get("selector_space"))
            Z, y = pv.Z, np.asarray(pv.y_oracle).astype(int)
            mino = int(y.mean() < 0.5)
            rng = np.random.default_rng(0)
            rec = {"dataset": ds, "variant": v, "n_groups": int(len(y)), "attack_share": float(y.mean()),
                   "minority_class": mino, "minority_share": float((y == mino).mean()),
                   "knn_purity_minority": knn_purity(Z, y, mino, rng), "knn_purity_attack": knn_purity(Z, y, 1, rng)}
            for k in (10, 20):
                acc = {"minority_in_own_clusters": [], "n_minority_clusters": [], "typical_is_minority": [], "centroid_is_minority": []}
                for seed in range(10):
                    r = np.random.default_rng(1000 + seed)
                    labels, centers = _kmeans(Z, k, r)
                    own = nmc = typ = cen = 0
                    for c in range(len(centers)):
                        mem = np.flatnonzero(labels == c)
                        if not mem.size:
                            continue
                        ym = y[mem] == mino
                        if ym.mean() > 0.5:
                            own += int(ym.sum()); nmc += 1
                        typ += int(y[mem[tc._most_typical(Z[mem], r)]] == mino)
                        cen += int(y[mem[np.argmin(sq_dists_to(Z[mem], centers[c]))]] == mino)
                    acc["minority_in_own_clusters"].append(own / max(int((y == mino).sum()), 1))
                    acc["n_minority_clusters"].append(nmc); acc["typical_is_minority"].append(typ); acc["centroid_is_minority"].append(cen)
                for kk, vv in acc.items():
                    rec[f"{kk}_k{k}"] = float(np.mean(vv))
                rec[f"typical_zero_minority_runs_k{k}"] = int(sum(t == 0 for t in acc["typical_is_minority"]))
                rec[f"centroid_zero_minority_runs_k{k}"] = int(sum(t == 0 for t in acc["centroid_is_minority"]))
            rows.append(rec)
            print(json.dumps(rec), flush=True)
            (out / "separation.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
