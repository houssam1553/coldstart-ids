"""Label-selection strategies (pluggable).

A strategy sees the *unlabelled* pool, represented as one row per duplicate group,
and returns `budget` distinct group indices. The budget therefore always counts
distinct feature vectors (what an analyst actually has to inspect).

Registered strategies:
  random, dedup_random                 (this file)
  kmeans_centroids, typiclust          (clustering.py)
  kcenter, probcover                   (coverage.py)
  margin                               (uncertainty.py, uses labels in the loop)
  stratified_oracle, balanced_oracle   (oracle.py, oracles, never in the decision rule)
  anomaly_top, random_both             (baselines.py; random_both uses labels: a control)
To add one: subclass Selector, set `name`, decorate with @register, import it below.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import GID

SELECTORS: dict[str, type["Selector"]] = {}


def register(cls):
    SELECTORS[cls.name] = cls
    return cls


@dataclass
class PoolView:
    """Unlabelled pool, one entry per duplicate group.

    X           : float32 features of each group's representative (its earliest flow)
                  NB: in a label-conflicting group the analyst sees the representative's label.
    group_ids   : the `_gid` of each group
    sizes       : number of pool flows in each group
    row_group   : for every pool *row*, the index of its group (used by row-level random)
    y_oracle    : label of each representative. Only the oracle-style selectors and the
                  labelling step may read it; unsupervised selectors must not.
    """

    X: np.ndarray
    group_ids: np.ndarray
    sizes: np.ndarray
    row_group: np.ndarray
    y_oracle: np.ndarray
    attack_oracle: np.ndarray
    Z: np.ndarray | None = None  # pool-fitted embedding for geometric selectors (see space.py)
    space: object = None         # the fitted SelectorSpace (re-used by the one-class kNN detector)

    @property
    def n_groups(self) -> int:
        return len(self.group_ids)


def build_pool_view(pool: pd.DataFrame, features: list[str], label: str, attack: str,
                    time_col: str | None = None, space_kwargs: dict | None = None,
                    label_mode: str = "earliest") -> PoolView:
    """label_mode - how a group of identical vectors gets its label when its pool rows disagree:
      earliest          : the label of its earliest flow (main protocol)
      majority          : the majority label in the pool (ties -> attack); class = most common
                          attack class among the majority-label rows
      exclude_conflicts : groups whose pool rows disagree are removed from the pool"""
    if time_col is not None:
        pool = pool.sort_values([time_col, "_row"], kind="stable").reset_index(drop=True)
    if label_mode == "exclude_conflicts":
        nlab = pool.groupby(GID)[label].transform("nunique")
        pool = pool[nlab.to_numpy() == 1].reset_index(drop=True)
    codes, uniques = pd.factorize(pool[GID], sort=False)
    first_idx = pd.Series(np.arange(len(codes))).groupby(codes).first().to_numpy()
    reps = pool.iloc[first_idx].copy()
    if label_mode == "majority":
        lab = pool[label].to_numpy().astype(int)
        frac = np.bincount(codes, weights=lab) / np.bincount(codes)
        maj = (frac >= 0.5).astype(int)
        reps[label] = maj
        sub = pd.DataFrame({"g": codes, "a": pool[attack].astype(str).to_numpy(), "l": lab})
        sub = sub[sub["l"].to_numpy() == maj[sub["g"].to_numpy()]]
        reps[attack] = sub.groupby("g")["a"].agg(lambda x: x.value_counts().index[0]).reindex(np.arange(len(uniques))).to_numpy()
    elif label_mode != "earliest" and label_mode != "exclude_conflicts":
        raise ValueError(f"unknown label_mode {label_mode}")
    from .space import SelectorSpace

    X = reps[features].to_numpy(np.float32)
    space = SelectorSpace.fit(X, **(space_kwargs or {}))
    return PoolView(
        Z=space.transform(X),
        space=space,
        X=X,
        group_ids=np.asarray(uniques, dtype=np.uint64),
        sizes=np.bincount(codes),
        row_group=codes.astype(np.int64),
        y_oracle=reps[label].to_numpy().astype(int),
        attack_oracle=reps[attack].astype(str).to_numpy(),
    )


class Selector(ABC):
    name: str = "base"
    uses_labels: bool = False  # True for iterative (uncertainty) or oracle strategies

    @abstractmethod
    def select(self, pool: PoolView, budget: int, rng: np.random.Generator) -> np.ndarray:
        """Return `budget` distinct group indices into the PoolView."""


@register
class RandomRows(Selector):
    """What an analyst does without tooling: sample flows uniformly, so big duplicate
    groups (floods, scans) are picked proportionally more often. Rows are drawn until
    `budget` distinct groups are seen."""

    name = "random"

    def select(self, pool, budget, rng):
        perm = rng.permutation(len(pool.row_group))
        groups = pd.unique(pool.row_group[perm])
        return np.asarray(groups[: min(budget, pool.n_groups)], dtype=np.int64)


@register
class DedupRandom(Selector):
    """Uniform over distinct feature vectors - the main baseline every strategy is tested against."""

    name = "dedup_random"

    def select(self, pool, budget, rng):
        return rng.choice(pool.n_groups, size=min(budget, pool.n_groups), replace=False).astype(np.int64)


def get_selector(name: str, **kwargs) -> Selector:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector '{name}'. Registered: {sorted(SELECTORS)}")
    return SELECTORS[name](**kwargs)


# strategies register themselves on import
from . import baselines, claire, clustering, coverage, hybrids, oracle, uncertainty  # noqa: E402,F401
