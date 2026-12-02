"""Pluggable learners. Binary: return P(attack). Multi-class: return predicted class names.

Low-budget edge case handled here, not in each experiment: if the labelled set
contains only one class (common at budgets 10-20), no classifier can be trained.
Binary -> constant score equal to the labelled attack rate (ranking metrics drop to
chance, so the run counts as a failure instead of crashing or being dropped).
Multi-class -> predict that single class everywhere.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

LEARNERS: dict[str, Callable[[int, int], object]] = {}


def register(name: str):
    def deco(fn):
        LEARNERS[name] = fn
        return fn

    return deco


@register("rf")
def _rf(seed: int, n_train: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)


@register("xgb")
def _xgb(seed: int, n_train: int):
    from xgboost import XGBClassifier

    # min_child_weight is a minimum HESSIAN sum (p(1-p) per sample, <= 0.25), not a sample
    # count. With the default 1, a leaf needs >= 4 samples, so with 10-20 labels XGBoost
    # often grows no tree at all and returns a constant score (pilot v1, 2026-11-02).
    # Allow single-sample leaves at small n; keep the default once there is enough data.
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist",
                         n_jobs=-1, random_state=seed, min_child_weight=0 if n_train < 1000 else 1,
                         verbosity=0)


def _signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


@register("lr")
def _lr(seed: int, n_train: int):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         FunctionTransformer(_signed_log1p), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0, random_state=seed))


@register("tabpfn")
def _tabpfn(seed: int, n_train: int):
    """Optional: `pip install tabpfn`. Downloads model weights on first use (needs internet);
    check the TabPFN licence terms yourself before publishing results with it.
    Prediction on CPU is slow, so cap its test set with experiment.learner_test_cap."""
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as e:
        raise ImportError("learner 'tabpfn' needs `pip install tabpfn`") from e
    return TabPFNClassifier(device="cpu", random_state=seed)


def _predict_batched(model, X, method: str, batch: int = 50_000):
    f = getattr(model, method)
    if len(X) <= batch:
        return f(X)
    return np.concatenate([f(X[i:i + batch]) for i in range(0, len(X), batch)])


def fit_predict_proba(name: str, X_train, y_train, X_test, seed: int) -> tuple[np.ndarray, dict]:
    """Binary: fit learner `name`, return (P(attack) on X_test, info)."""
    y_train = np.asarray(y_train).astype(int)
    classes = np.unique(y_train)
    if classes.size < 2:
        p = float(classes[0]) if classes.size else 0.5
        return np.full(len(X_test), p, dtype=np.float32), {"degenerate_single_class": True}
    model = LEARNERS[name](seed, len(y_train))
    model.fit(X_train, y_train)
    proba = _predict_batched(model, X_test, "predict_proba")[:, list(model.classes_).index(1)]
    return proba.astype(np.float32), {"degenerate_single_class": False}


def fit_predict_multiclass(name: str, X_train, names_train, X_test, seed: int) -> np.ndarray:
    """Multi-class on attack names. Classes never labelled can never be predicted -
    that is the point of measuring per-class recall at low budgets."""
    names_train = np.asarray(names_train).astype(str)
    classes, y = np.unique(names_train, return_inverse=True)
    if classes.size < 2:
        return np.full(len(X_test), classes[0] if classes.size else "", dtype=object)
    model = LEARNERS[name](seed, len(y))
    model.fit(X_train, y)
    pred = _predict_batched(model, X_test, "predict").astype(int)
    return classes[pred]
