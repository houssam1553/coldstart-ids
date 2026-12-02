"""CLAIRE - our re-implementation of Almalawi, "CLAIRE: A Four-Layer Active Learning
Framework for Enhanced IoT Intrusion Detection", Electronics 14(22):4547, 2025.

The authors released no code. We follow Section 3 of the paper; where it leaves a
choice open we state ours (all listed here, and to be listed in the paper):

  Space    : the pool-fitted SelectorSpace (median impute, signed log1p, z-score), the
             same space every other selector uses. (The paper uses raw features.)
  Layer 1  : Various-Widths Clustering, approximated. A cluster larger than s_max is
             split with a width learned from that cluster (w = width_factor x mean
             distance to its centroid): leaders are chosen by sequential leader
             clustering on a random sample of the cluster, every member joins its
             nearest leader, and sub-clusters are re-processed until all are <= s_max
             (s_max = 1000, as in the paper). If a width yields one leader it is halved.
             The merge step of the original VWC is omitted. Each cluster -> its medoid.
  Layer 2  : EM (diagonal Gaussian mixture) on the medoids, components chosen by BIC
             from {2, 5, 10, 20, 30}. Cluster variance = mean per-feature variance.
             tau_low / tau_high are searched over quantile pairs to maximise the
             separation ratio SR = mean var(alpha) / mean var(gamma), as the paper says;
             alpha clusters keep all medoids, gamma keep their medoid, beta are split
             again by EM into up to 3 sub-clusters, each giving its medoid.
  Layer 3  : farthest-first (max-min) selection with Manhattan distance from a random
             start, k = ceil(B / 2) seeds. (The paper leaves k to the user.)
  Layer 4  : ensemble of a decision tree (J48 stand-in) and a random forest trained on
             the attack-class labels; average class probabilities; label the top-b
             entropy flows; b = ceil((B - k) / 5), i.e. about five rounds. If the labels
             so far hold one class only, entropy is zero everywhere: that round is a
             random draw and is counted (last_fallback_rounds).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import PoolView, Selector, register
from .clustering import _fill


def _medoid(Zc: np.ndarray) -> int:
    if len(Zc) <= 2:
        return 0
    sq = np.einsum("ij,ij->i", Zc, Zc)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Zc @ Zc.T), 0)
    return int(np.argmin(np.sqrt(d2).sum(1)))


def _leaders(Zs: np.ndarray, w: float) -> np.ndarray:
    """Sequential leader clustering on a sample: a point becomes a leader if no leader is within w."""
    lead = [0]
    L = Zs[[0]]
    for i in range(1, len(Zs)):
        d = np.sqrt(((L - Zs[i]) ** 2).sum(1)).min()
        if d > w:
            lead.append(i)
            L = Zs[lead]
    return np.asarray(lead)


def _nearest(Z: np.ndarray, C: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty(len(Z), dtype=np.int64)
    cs = np.einsum("ij,ij->i", C, C)
    for s in range(0, len(Z), chunk):
        e = min(s + chunk, len(Z))
        d2 = cs[None, :] - 2.0 * (Z[s:e] @ C.T)
        out[s:e] = d2.argmin(1)
    return out


@register
class Claire(Selector):
    name = "claire"
    uses_labels = True

    def __init__(self, s_max: int = 1000, width_factor: float = 0.5, leader_sample: int = 3000,
                 rounds: int = 5, n_estimators: int = 50, candidate_cap: int = 50000,
                 seed_frac: float = 0.5, use_layer2: bool = True, random_seed: bool = False):
        self.seed_frac, self.use_layer2, self.random_seed = seed_frac, use_layer2, random_seed
        self.s_max, self.width_factor, self.leader_sample = s_max, width_factor, leader_sample
        self.rounds, self.n_estimators, self.candidate_cap = rounds, n_estimators, candidate_cap
        self.last_fallback_rounds = 0

    # ---------- layer 1 ----------
    def _vwc(self, Z, rng) -> list[np.ndarray]:
        queue, final = [np.arange(len(Z))], []
        while queue:
            idx = queue.pop()
            if idx.size <= self.s_max:
                final.append(idx)
                continue
            Zc = Z[idx]
            w = self.width_factor * float(np.sqrt(((Zc - Zc.mean(0)) ** 2).sum(1)).mean())
            samp = idx if idx.size <= self.leader_sample else rng.choice(idx, self.leader_sample, replace=False)
            Zs = Z[rng.permutation(samp)]
            for _ in range(30):
                lead = _leaders(Zs, w) if w > 0 else np.array([0])
                if lead.size > 1:
                    break
                w /= 2
            if lead.size <= 1:  # identical points (cannot happen with distinct groups, but be safe)
                final += list(np.array_split(rng.permutation(idx), math.ceil(idx.size / self.s_max)))
                continue
            assign = _nearest(Zc, Zs[lead])
            parts = [idx[assign == j] for j in range(lead.size)]
            parts = [p for p in parts if p.size]
            if len(parts) == 1:  # no progress: force a split
                parts = list(np.array_split(rng.permutation(idx), 2))
            queue += parts
        return final

    # ---------- layer 2 ----------
    def _em(self, X, k_grid, rng):
        from sklearn.mixture import GaussianMixture

        best, best_bic = None, np.inf
        for k in k_grid:
            if k > max(1, len(X) // 5):
                continue
            seed = int(rng.integers(2**31 - 1))
            gm = None
            # Near-identical medoids give collapsed components; raise the covariance floor
            # step by step (failures seen on UNSW 6 h, 3 Nov 2026), skip k if it never fits.
            for reg in (1e-4, 1e-3, 1e-2, 1e-1):
                try:
                    gm = GaussianMixture(k, covariance_type="diag", random_state=seed, reg_covar=reg).fit(X)
                    break
                except ValueError:
                    gm = None
            if gm is None:
                continue
            bic = gm.bic(X)
            if bic < best_bic:
                best, best_bic = gm, bic
        if best is None:
            return np.zeros(len(X), dtype=int)
        return best.predict(X)

    def _refine(self, Z, med, rng) -> np.ndarray:
        Xm = Z[med]
        lab = self._em(Xm, (2, 5, 10, 20, 30), rng)
        clusters = [np.flatnonzero(lab == c) for c in np.unique(lab)]
        var = np.array([Xm[c].var(0).mean() if c.size > 1 else 0.0 for c in clusters])
        best_sr, lo, hi = -1.0, None, None
        for ql in (0.2, 0.3, 0.4):
            for qh in (0.6, 0.7, 0.8):
                tl, th = np.quantile(var, ql), np.quantile(var, qh)
                a, g = var[var >= th], var[var < tl]
                if a.size and g.size and g.mean() > 0:
                    sr = a.mean() / g.mean()
                    if sr > best_sr:
                        best_sr, lo, hi = sr, tl, th
        if lo is None:  # degenerate variances: treat everything as moderate
            lo, hi = -np.inf, np.inf
        keep = []
        for c, v in zip(clusters, var):
            if v >= hi:  # alpha: heterogeneous, keep every medoid
                keep += list(c)
            elif v < lo:  # gamma: homogeneous, keep its medoid
                keep.append(c[_medoid(Xm[c])])
            else:  # beta: split again by EM
                sub = self._em(Xm[c], (2, 3), rng) if c.size >= 10 else np.zeros(c.size, dtype=int)
                for s in np.unique(sub):
                    cc = c[sub == s]
                    keep.append(cc[_medoid(Xm[cc])])
        return med[np.unique(np.asarray(keep, dtype=np.int64))]

    # ---------- layer 3 ----------
    @staticmethod
    def _dispersion(Z, cand, k, rng) -> list[int]:
        if cand.size <= k:
            return list(cand)
        first = int(rng.integers(cand.size))
        chosen = [first]
        mind = np.abs(Z[cand] - Z[cand[first]]).sum(1)
        for _ in range(k - 1):
            nxt = int(np.argmax(mind))
            if mind[nxt] <= 0:
                break
            chosen.append(nxt)
            np.minimum(mind, np.abs(Z[cand] - Z[cand[nxt]]).sum(1), out=mind)
        return list(cand[chosen])

    def select(self, pool: PoolView, budget, rng):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier

        Z = pool.Z.astype(np.float32)
        n = len(Z)
        budget = min(budget, n)
        self.last_fallback_rounds = 0

        k = min(budget, math.ceil(budget * self.seed_frac))
        if self.random_seed:  # ablation: Layers 1-3 replaced by distinct random flows
            self.last_n_layer1 = self.last_n_final = 0
            chosen = [int(i) for i in rng.choice(n, k, replace=False)]
        else:
            clusters = self._vwc(Z, rng)
            med = np.array([c[_medoid(Z[c])] for c in clusters], dtype=np.int64)
            final = self._refine(Z, med, rng) if self.use_layer2 else med
            self.last_n_layer1, self.last_n_final = int(med.size), int(final.size)
            chosen = [int(i) for i in _fill(self._dispersion(Z, final, k, rng), n, k, rng)]
        self.last_seed_size = len(chosen)

        b = max(1, math.ceil((budget - len(chosen)) / self.rounds))
        while len(chosen) < budget:
            m = min(b, budget - len(chosen))
            mask = np.ones(n, dtype=bool)
            mask[chosen] = False
            remaining = np.flatnonzero(mask)
            y = pool.attack_oracle[chosen].astype(str)  # the analyst's answers so far
            if np.unique(y).size < 2:
                self.last_fallback_rounds += 1
                chosen += list(rng.choice(remaining, m, replace=False))
                continue
            cand = remaining if remaining.size <= self.candidate_cap else rng.choice(remaining, self.candidate_cap, replace=False)
            s = int(rng.integers(2**31 - 1))
            models = [DecisionTreeClassifier(random_state=s),
                      RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=-1, random_state=s)]
            P = 0
            for mdl in models:
                with warnings.catch_warnings():  # "many classes for few samples" is expected here
                    warnings.simplefilter("ignore")
                    mdl.fit(pool.X[chosen], y)
                P = P + mdl.predict_proba(pool.X[cand])  # same class order (sorted labels)
            P = P / len(models)
            H = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
            order = np.lexsort((rng.random(cand.size), -H))  # highest entropy, random tie-break
            chosen += list(cand[order[:m]])
        return np.asarray(chosen, dtype=np.int64)


# ---------- component ablation (reviewer request, 8 Nov 2026) ----------
@register
class ClaireNoL4(Claire):
    """Whole budget to the label-free seeding (Layers 1-3); no uncertainty rounds."""
    name = "claire_noL4"

    def __init__(self, **kw):
        kw.setdefault("seed_frac", 1.0)
        super().__init__(**kw)


@register
class ClaireNoL2(Claire):
    """Layer 2 (EM refinement) skipped: dispersion runs on all Layer-1 medoids."""
    name = "claire_noL2"

    def __init__(self, **kw):
        kw.setdefault("use_layer2", False)
        super().__init__(**kw)


@register
class ClaireRandSeed(Claire):
    """Layers 1-3 replaced by random distinct flows; Layer 4 rounds unchanged."""
    name = "claire_randseed"

    def __init__(self, **kw):
        kw.setdefault("random_seed", True)
        super().__init__(**kw)
