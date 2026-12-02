"""Margin uncertainty after a small random seed set (classic pool-based active learning).

Protocol: `seed_size` labels by dedup-random, then rounds of `batch_size`: fit a
random forest on the labels so far, score the pool, label the smallest-margin
groups. If the labelled set has only one class, no margin exists: that round falls
back to dedup-random (and the fallback is counted - at budgets <= 20 this is the
cold-start failure mode of uncertainty sampling, and is part of the result).

When budget <= seed_size this selector IS dedup-random; say so in the paper rather
than reporting it as a separate data point.
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register


@register
class MarginUncertainty(Selector):
    name = "margin"
    uses_labels = True

    def __init__(self, seed_size: int = 10, batch_size: int = 10, n_estimators: int = 100, candidate_cap: int = 50000):
        self.seed_size, self.batch_size = seed_size, batch_size
        self.n_estimators, self.candidate_cap = n_estimators, candidate_cap
        self.last_fallback_rounds = 0

    def select(self, pool: PoolView, budget, rng):
        from sklearn.ensemble import RandomForestClassifier

        n = pool.n_groups
        budget = min(budget, n)
        chosen = list(rng.choice(n, size=min(self.seed_size, budget), replace=False))
        self.last_fallback_rounds = 0
        while len(chosen) < budget:
            k = min(self.batch_size, budget - len(chosen))
            mask = np.ones(n, dtype=bool)
            mask[chosen] = False
            remaining = np.flatnonzero(mask)
            y = pool.y_oracle[chosen]  # the analyst's answers so far
            if np.unique(y).size < 2:
                self.last_fallback_rounds += 1
                chosen += list(rng.choice(remaining, k, replace=False))
                continue
            rf = RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=-1,
                                        random_state=int(rng.integers(2**31 - 1)))
            rf.fit(pool.X[chosen], y)
            cand = remaining if remaining.size <= self.candidate_cap else rng.choice(remaining, self.candidate_cap, replace=False)
            p = rf.predict_proba(pool.X[cand])
            ps = np.sort(p, axis=1)
            margin = ps[:, -1] - ps[:, -2]
            # random tie-break: many forest margins are exactly equal at tiny n
            order = np.lexsort((rng.random(cand.size), margin))
            chosen += list(cand[order[:k]])
        return np.asarray(chosen, dtype=np.int64)
