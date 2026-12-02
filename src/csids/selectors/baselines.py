"""Extra baselines for the full study (2026-11-02), answering "any outlier-seeker would win".

anomaly_top  : label the B most anomalous distinct flows (Isolation Forest on the pool
               embedding). Label-free. If it matches TypiClust, the gain is just
               "find outliers"; if TypiClust wins, typicality and coverage matter.
random_both  : dedup-random, redrawn until the labelled set holds at least one benign
               and one attack flow. USES LABELS (a control, never in the GO/STOP rule):
               it isolates "the gain is only from having both classes".
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register


@register
class AnomalyTop(Selector):
    name = "anomaly_top"

    def __init__(self, n_estimators: int = 200, max_samples: int = 256, cap: int = 200000):
        self.n_estimators, self.max_samples, self.cap = n_estimators, max_samples, cap

    def select(self, pool: PoolView, budget, rng):
        from sklearn.ensemble import IsolationForest

        Z = pool.Z
        f = IsolationForest(n_estimators=self.n_estimators, max_samples=min(self.max_samples, len(Z)),
                            random_state=int(rng.integers(2**31 - 1)), n_jobs=-1).fit(Z)
        score = -f.score_samples(Z)
        order = np.lexsort((rng.random(len(Z)), -score))  # most anomalous first, random tie-break
        return order[: min(budget, len(Z))].astype(np.int64)


@register
class RandomBoth(Selector):
    name = "random_both"
    uses_labels = True

    def __init__(self, max_tries: int = 1000):
        self.max_tries = max_tries
        self.last_tries = 0

    def select(self, pool: PoolView, budget, rng):
        n = pool.n_groups
        budget = min(budget, n)
        for t in range(1, self.max_tries + 1):
            idx = rng.choice(n, size=budget, replace=False)
            if np.unique(pool.y_oracle[idx]).size == 2 or budget < 2:
                self.last_tries = t
                return idx.astype(np.int64)
        # very rare class: force one of each, rest random
        self.last_tries = self.max_tries
        a = rng.choice(np.flatnonzero(pool.y_oracle == 1))
        b = rng.choice(np.flatnonzero(pool.y_oracle == 0))
        rest = rng.choice(np.setdiff1d(np.arange(n), [a, b]), budget - 2, replace=False)
        return np.r_[a, b, rest].astype(np.int64)
