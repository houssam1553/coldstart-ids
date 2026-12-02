"""Reviewer round 2 (2026-11-11): hybrids for the unknown-balance case, and a control.

kmeans_random  : k = B clusters, one RANDOM member per cluster. Control that separates
                 "one label per cluster" from "which member" (centroid-nearest vs densest).
hybrid_kc_km   : label-free. First B//2 picks by k-center (finds a rare class), the rest by
                 k-means centroids on k = B - B//2 clusters (typical flows).
adaptive_kc    : uses the labels of its own picks. First B//2 picks by k-center; if they
                 hold both classes the rest are k-means centroids, otherwise k-center goes on.
                 The rule was fixed before any run.
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register
from .clustering import _fill, _kmeans
from .space import sq_dists_to


def _kcenter(Z, m, rng, chosen=None):
    n = len(Z)
    chosen = list(chosen or [])
    if m <= 0:  # B = 1: no k-center half; without this the random start made k-means get k = 0
        return chosen
    if not chosen:
        chosen = [int(rng.integers(n))]
        mind = sq_dists_to(Z, Z[chosen[0]])
    else:
        mind = sq_dists_to(Z, Z[chosen[0]])
        for c in chosen[1:]:
            np.minimum(mind, sq_dists_to(Z, Z[c]), out=mind)
    while len(chosen) < m:
        nxt = int(np.argmax(mind))
        if mind[nxt] <= 0:
            break
        chosen.append(nxt)
        np.minimum(mind, sq_dists_to(Z, Z[nxt]), out=mind)
    return chosen


def _centroid_picks(Z, k, rng, taken):
    labels, centers = _kmeans(Z, k, rng)
    taken = set(taken)
    out = []
    for c in range(len(centers)):
        members = np.flatnonzero(labels == c)
        if not members.size:
            continue
        for j in members[np.argsort(sq_dists_to(Z[members], centers[c]))]:
            if int(j) not in taken:
                out.append(int(j))
                taken.add(int(j))
                break
    return out


@register
class KMeansRandom(Selector):
    name = "kmeans_random"

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        labels, centers = _kmeans(Z, budget, rng)
        chosen = []
        for c in range(len(centers)):
            members = np.flatnonzero(labels == c)
            if members.size:
                chosen.append(int(rng.choice(members)))
        return _fill(chosen, len(Z), budget, rng)


@register
class HybridKCenterKMeans(Selector):
    name = "hybrid_kc_km"

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        first = _kcenter(Z, budget // 2, rng)
        rest = _centroid_picks(Z, budget - len(first), rng, first)
        return _fill(first + rest, len(Z), budget, rng)


@register
class AdaptiveKCenter(Selector):
    name = "adaptive_kc"
    uses_labels = True

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        first = _kcenter(Z, budget // 2, rng)
        y = np.asarray(pool.y_oracle)[first]
        if 0 < y.sum() < len(y):
            rest = _centroid_picks(Z, budget - len(first), rng, first)
            chosen = first + rest
        else:
            chosen = _kcenter(Z, budget, rng, chosen=first)
        return _fill(chosen, len(Z), budget, rng)
