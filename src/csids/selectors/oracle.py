"""Stratified class oracle - an UPPER BOUND, not a method.

It reads the true attack class of every pool group (impossible in deployment) and
spreads the budget round-robin over the classes present in the pool. It answers
"how much of the gap to perfect selection is about class coverage?". Never include
it in the 'any strategy beats dedup-random' decision.
"""
from __future__ import annotations

import numpy as np

from . import PoolView, Selector, register


@register
class StratifiedOracle(Selector):
    name = "stratified_oracle"
    uses_labels = True

    def select(self, pool: PoolView, budget, rng):
        budget = min(budget, pool.n_groups)
        classes = np.unique(pool.attack_oracle)
        queues = [list(rng.permutation(np.flatnonzero(pool.attack_oracle == c))) for c in rng.permutation(classes)]
        chosen = []
        while len(chosen) < budget:
            for q in queues:
                if q and len(chosen) < budget:
                    chosen.append(q.pop())
        return np.asarray(chosen, dtype=np.int64)


@register
class BalancedOracle(Selector):
    """Oracle v2 (2026-11-02): half the budget benign, half spread round-robin over the
    attack classes in the pool. The v1 oracle gave benign 1/n_classes of the budget and
    was the WORST strategy on ToN-IoT: a detector judged at 1% FPR needs to see benign
    diversity, not only attack diversity. Still an oracle - never in the GO/STOP rule."""

    name = "balanced_oracle"
    uses_labels = True

    def select(self, pool: PoolView, budget, rng):
        budget = min(budget, pool.n_groups)
        benign = np.flatnonzero(pool.y_oracle == 0)
        n_ben = min(len(benign), int(np.ceil(budget / 2)))
        chosen = list(rng.choice(benign, n_ben, replace=False)) if n_ben else []
        att = pool.y_oracle == 1
        classes = np.unique(pool.attack_oracle[att])
        queues = [list(rng.permutation(np.flatnonzero(att & (pool.attack_oracle == c)))) for c in rng.permutation(classes)]
        while len(chosen) < budget and any(queues):
            for q in queues:
                if q and len(chosen) < budget:
                    chosen.append(q.pop())
        if len(chosen) < budget:  # not enough attacks: top up with benign
            rest = np.setdiff1d(benign, chosen)
            chosen += list(rng.choice(rest, budget - len(chosen), replace=False))
        return np.asarray(chosen, dtype=np.int64)
