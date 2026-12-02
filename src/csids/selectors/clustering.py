"""Representativeness-based selectors: k-means centroids and TypiClust.

TypiClust follows Hacohen, Dekel & Weinshall, "Active Learning on a Budget:
Opposite Strategies Suit High and Low Budgets", ICML 2022 (arXiv 2202.02794):
cluster into |L| + B clusters (here |L| = 0, so B), visit clusters from largest to
smallest, and take each cluster's most *typical* point, typicality(x) =
1 / mean distance to its k nearest neighbours inside the cluster (k = 20).
The original works in a self-supervised embedding; on tabular flows we use the
pool-fitted SelectorSpace instead (state this in the paper as an adaptation).

Note on duplicates: points are distinct feature vectors, so cluster size counts
distinct behaviours, not traffic volume. A 1M-flow DDoS made of 40 distinct vectors
is a *small* cluster here. That is deliberate (budgets count distinct vectors) and
is itself something to discuss.
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register
from .space import sq_dists_to


def _kmeans(Z: np.ndarray, k: int, rng: np.random.Generator, batch_threshold: int = 20000):
    from sklearn.cluster import KMeans, MiniBatchKMeans

    seed = int(rng.integers(2**31 - 1))
    k = min(k, len(Z))
    if len(Z) > batch_threshold:
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3, max_iter=100)
    else:
        km = KMeans(n_clusters=k, random_state=seed, n_init=3)
    labels = km.fit_predict(Z)
    return labels, km.cluster_centers_


def _fill(chosen: list[int], n: int, budget: int, rng) -> np.ndarray:
    """Top up with random distinct points if clustering produced empty/duplicate picks."""
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < budget:
        rest = np.setdiff1d(np.arange(n), chosen)
        chosen += list(rng.choice(rest, budget - len(chosen), replace=False))
    return np.asarray(chosen[:budget], dtype=np.int64)


@register
class KMeansCentroids(Selector):
    """k = B clusters; label the real point closest to each centroid."""

    name = "kmeans_centroids"

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        labels, centers = _kmeans(Z, budget, rng)
        chosen = []
        for c in range(len(centers)):
            members = np.flatnonzero(labels == c)
            if members.size:
                chosen.append(int(members[np.argmin(sq_dists_to(Z[members], centers[c]))]))
        return _fill(chosen, len(Z), budget, rng)


@register
class TypiClust(Selector):
    name = "typiclust"

    def __init__(self, knn: int = 20, max_cluster_candidates: int = 20000, min_cluster_size: int = 1):
        self.knn = knn
        self.max_cand = max_cluster_candidates
        self.min_size = min_cluster_size

    def _most_typical(self, Zc: np.ndarray, rng) -> int:
        from sklearn.neighbors import NearestNeighbors

        n = len(Zc)
        if n <= 2:
            return 0
        cand = np.arange(n) if n <= self.max_cand else rng.choice(n, self.max_cand, replace=False)
        k = min(self.knn, len(cand) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Zc[cand])
        d, _ = nn.kneighbors(Zc[cand])
        typ = 1.0 / (d[:, 1:].mean(1) + 1e-12)  # column 0 is the point itself
        return int(cand[np.argmax(typ)])

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        labels, _ = _kmeans(Z, budget, rng)
        sizes = np.bincount(labels, minlength=labels.max() + 1)
        order = np.argsort(-sizes, kind="stable")
        chosen = []
        for c in order:
            if sizes[c] < self.min_size or len(chosen) >= budget:
                continue
            members = np.flatnonzero(labels == c)
            chosen.append(int(members[self._most_typical(Z[members], rng)]))
        return _fill(chosen, len(Z), budget, rng)
