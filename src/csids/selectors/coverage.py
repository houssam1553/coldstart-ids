"""Coverage-based selectors: k-center greedy (coreset) and ProbCover.

k-center greedy: Sener & Savarese, "Active Learning for Convolutional Neural
Networks: A Core-Set Approach", ICLR 2018 (arXiv 1708.00489). Farthest-first
traversal from a random start. Known to pick outliers at tiny budgets - in NIDS
those outliers are often rare attacks, which is exactly why it is worth testing.

ProbCover: Yehuda, Dekel, Hacohen & Weinshall, "Active Learning Through a Covering
Lens", NeurIPS 2022 (arXiv 2205.11320). Pick points greedily to maximise the number
of points covered by delta-balls. delta is chosen as in the paper: the largest
radius whose balls are "pure" for >= alpha (0.95) of points w.r.t. k-means
pseudo-labels. We compute purity exactly: a ball around x is pure iff the nearest
point with a *different* pseudo-label is farther than delta, so
delta = (1 - alpha)-quantile of that distance.
For memory, ProbCover runs on a random subsample of the pool (default 20k
distinct vectors) - an approximation to declare in the paper.
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register
from .clustering import _fill, _kmeans
from .space import sq_dists_to


@register
class KCenterGreedy(Selector):
    name = "kcenter"

    def select(self, pool: PoolView, budget, rng):
        Z = pool.Z
        n = len(Z)
        first = int(rng.integers(n))
        chosen = [first]
        mind = sq_dists_to(Z, Z[first])
        for _ in range(min(budget, n) - 1):
            nxt = int(np.argmax(mind))
            if mind[nxt] <= 0:  # everything left is a duplicate of a centre
                break
            chosen.append(nxt)
            np.minimum(mind, sq_dists_to(Z, Z[nxt]), out=mind)
        return _fill(chosen, n, budget, rng)


def _dist_to_other_cluster(Z: np.ndarray, labels: np.ndarray, chunk: int = 1024) -> np.ndarray:
    out = np.empty(len(Z), dtype=np.float32)
    sq = np.einsum("ij,ij->i", Z, Z)
    for s in range(0, len(Z), chunk):
        e = min(s + chunk, len(Z))
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * (Z[s:e] @ Z.T)
        d2[labels[s:e, None] == labels[None, :]] = np.inf
        out[s:e] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


@register
class ProbCover(Selector):
    name = "probcover"

    def __init__(self, subsample: int = 20000, purity: float = 0.95, pseudo_k: int = 20, max_edges: int = 20_000_000):
        self.subsample, self.purity, self.pseudo_k, self.max_edges = subsample, purity, pseudo_k, max_edges
        self.last_delta: float | None = None

    def select(self, pool: PoolView, budget, rng):
        from sklearn.neighbors import NearestNeighbors

        n_all = len(pool.Z)
        sub = np.arange(n_all) if n_all <= self.subsample else np.sort(rng.choice(n_all, self.subsample, replace=False))
        Z = pool.Z[sub].astype(np.float32)
        pl, _ = _kmeans(Z, self.pseudo_k, rng)
        d_other = _dist_to_other_cluster(Z, pl)
        finite = d_other[np.isfinite(d_other)]
        delta = float(np.quantile(finite, 1 - self.purity)) if finite.size else 0.0
        delta = max(delta, 1e-6)
        self.last_delta = delta

        # Dense pools (many near-identical vectors: ToN-IoT arrival windows, BoT-IoT) make the
        # delta-ball graph explode. Shrink delta until the graph fits, recording the final delta.
        # (2026-11-02: the first full-study run hit 90M edges and aborted.)
        # Estimate the edge count from a sample BEFORE building the graph, and shrink delta
        # until it fits, so the dense graph is never materialised.
        nn = NearestNeighbors().fit(Z)
        probe = Z[rng.choice(len(Z), min(300, len(Z)), replace=False)]
        shrinks = 0
        while shrinks < 25:
            counts_est = np.array([len(i) for i in nn.radius_neighbors(probe, radius=delta, return_distance=False)])
            if counts_est.mean() * len(Z) <= self.max_edges:
                break
            delta *= 0.7
            shrinks += 1
        A = nn.radius_neighbors_graph(Z, radius=delta, mode="connectivity").tocsr()
        if A.nnz > 2 * self.max_edges:
            raise MemoryError(f"ProbCover graph too dense ({A.nnz:,} edges) even after shrinking delta")
        self.last_delta = delta
        self.last_delta_shrinks = shrinks
        A.data[:] = 1
        uncovered = np.ones(len(Z), dtype=bool)
        counts = np.asarray(A.sum(axis=1)).ravel().astype(np.int64)  # uncovered points in each ball
        # Degenerate graph: if delta had to shrink so far that balls hold almost only their
        # centre, coverage carries no information. Record it so the paper can report it.
        self.last_degenerate = bool(counts.max() <= 1)
        chosen = []
        for _ in range(min(budget, len(Z))):
            # Random tie-break among the best balls. np.argmax returns the FIRST maximum, so
            # with many ties (tiny delta, e.g. UNSW) the picks were the lowest indices of the
            # sorted subsample - not a coverage choice at all (bug found 2026-11-02).
            best = counts.max()
            if best <= 0:
                break  # full coverage reached; _fill tops up randomly (as in the paper)
            ties = np.flatnonzero(counts == best)
            i = int(ties[rng.integers(ties.size)]) if ties.size > 1 else int(ties[0])
            chosen.append(i)
            newly = A.indices[A.indptr[i]:A.indptr[i + 1]]
            newly = newly[uncovered[newly]]
            uncovered[newly] = False
            if newly.size:  # A is symmetric: points whose ball contained a newly covered point lose 1 each
                counts -= np.asarray(A[newly].sum(axis=0)).ravel().astype(np.int64)
            counts[chosen] = -1
        picked = sub[np.asarray(chosen, dtype=np.int64)] if chosen else np.array([], dtype=np.int64)
        return _fill(list(picked), n_all, budget, rng)
