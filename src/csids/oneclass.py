"""Zero-attack-label arm (budget 0).

  iforest_unlabelled : Isolation Forest on the whole unlabelled pool. Truly zero labels.
                       Weak if attacks dominate the pool (BoT-IoT): it learns the attack
                       traffic as "normal". Report it anyway - it is the honest floor.
  iforest_benign     : Isolation Forest on pool flows that are benign.
  knn_benign         : mean distance to the k nearest benign pool vectors in the
                       pool-fitted SelectorSpace (a strong, simple novelty detector).

A suffix "@N" (knn_benign@100) caps the certified-benign flows at N, so the one-class arm
can be compared with supervised learners at a matched labelling effort.

The two "_benign" detectors assume the operator can certify a benign-only slice of
traffic without labelling attacks (e.g. a clean baseline capture). In the code that
slice is taken from the pool's true labels - state the assumption explicitly in the
paper: it costs no *attack* labels, but it is not free.

Scores are anomaly scores (higher = more likely attack), so ranking metrics apply
directly. Thresholded metrics (macro-F1) use the 99th percentile of the training
scores, i.e. a nominal 1% false-alarm rate on the training traffic.
"""
from __future__ import annotations

import numpy as np

DETECTORS = ("iforest_unlabelled", "iforest_benign", "knn_benign", "knn_unlabelled", "knn_contam<p>")


def fit_score(name: str, pool, X_test: np.ndarray, seed: int, benign_cap: int = 50000, knn_cap: int = 20000, k: int = 5):
    """`pool` is a selectors.PoolView. Returns (scores on X_test, threshold, info)."""
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer

    rng = np.random.default_rng(seed)
    if "@" in name:  # e.g. knn_benign@100 = the detector given only 100 certified-benign flows
        name, cap = name.split("@")
        benign_cap = knn_cap = int(cap)
    benign = np.flatnonzero(pool.y_oracle == 0)
    info = {"n_fit": 0, "benign_available": int(benign.size)}

    if name.startswith("iforest"):
        idx = np.arange(pool.n_groups) if name == "iforest_unlabelled" else benign
        if idx.size == 0:
            return np.zeros(len(X_test), np.float32), 0.0, {**info, "degenerate_no_benign": True}
        if idx.size > benign_cap:
            idx = rng.choice(idx, benign_cap, replace=False)
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(pool.X[idx])
        f = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1)
        f.fit(imp.transform(pool.X[idx]))
        train_s = -f.score_samples(imp.transform(pool.X[idx]))
        s = -f.score_samples(imp.transform(X_test))
        info["n_fit"] = int(idx.size)
    elif name == "knn_benign" or name == "knn_unlabelled" or name.startswith("knn_contam"):
        from sklearn.neighbors import NearestNeighbors

        if name == "knn_benign":  # oracle-certified benign flows (upper bound)
            pool_idx = benign
        elif name == "knn_unlabelled":  # no labels at all: every pool flow counts as "normal"
            pool_idx = np.arange(pool.n_groups)
        else:  # knn_contam<p>: a "clean" capture that actually holds p% attack flows
            frac = float(name[len("knn_contam"):]) / 100.0
            attack = np.flatnonzero(pool.y_oracle == 1)
            n_tot = min(knn_cap, benign.size + attack.size)
            n_att = min(attack.size, int(round(frac * n_tot)))
            n_ben = min(benign.size, n_tot - n_att)
            pool_idx = np.concatenate([rng.choice(benign, n_ben, replace=False) if n_ben else benign[:0],
                                       rng.choice(attack, n_att, replace=False) if n_att else attack[:0]])
            info["n_contaminating_attacks"] = int(n_att)
        if pool_idx.size <= k:
            return np.zeros(len(X_test), np.float32), 0.0, {**info, "degenerate_no_benign": True}
        idx = pool_idx if pool_idx.size <= knn_cap else rng.choice(pool_idx, knn_cap, replace=False)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(pool.Z[idx])
        d_tr, _ = nn.kneighbors(pool.Z[idx])
        train_s = d_tr[:, 1:].mean(1)  # exclude self
        Zt = pool.space.transform(X_test)
        s = np.concatenate([nn.kneighbors(Zt[i:i + 50000], n_neighbors=k)[0].mean(1)
                            for i in range(0, len(Zt), 50000)])
        info["n_fit"] = int(idx.size)
    else:
        raise KeyError(f"unknown detector '{name}'. Known: {DETECTORS}")
    thr = float(np.quantile(train_s, 0.99))
    return s.astype(np.float32), thr, info
