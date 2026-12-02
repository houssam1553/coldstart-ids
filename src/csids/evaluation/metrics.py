"""Binary detection metrics.

PR-AUC is reported twice on purpose:
  * pr_auc_attack : attack = positive class (the usual NIDS view);
  * pr_auc_benign : benign = positive, score = 1 - P(attack).
On NF-BoT-IoT-v3 (~99.7% attack) pr_auc_attack is ~1.0 for any non-random model and
says nothing; the benign-positive view (or recall at a fixed FPR on benign traffic)
is the informative one there. Always also report the chance level (= prevalence).

recall_at_fpr: the highest attack recall reachable while the false-positive rate on
benign test flows stays <= the target (default 1%). An operator-facing number.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true, score, max_fpr: float = 0.01) -> float:
    y_true = np.asarray(y_true)
    if y_true.min() == y_true.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, score)
    ok = fpr <= max_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def binary_metrics(y_true, p_attack, threshold: float = 0.5) -> dict:
    """threshold: decision threshold for macro-F1 (0.5 for probabilities; set it for anomaly scores)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(p_attack, dtype=np.float64)
    both = y.min() != y.max()
    pred = (s >= threshold).astype(int)
    return {
        "n_test": int(len(y)),
        "attack_prevalence": float(y.mean()),
        "pr_auc_attack": float(average_precision_score(y, s)) if both else float("nan"),
        "pr_auc_benign": float(average_precision_score(1 - y, -s)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if both else float("nan"),
        "recall_at_1pct_fpr": recall_at_fpr(y, s, 0.01),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "constant_score": bool(np.ptp(s) == 0),
    }


def per_class_recall(attack_names, y_true, p_attack, threshold: float = 0.5) -> dict:
    """Recall of the binary detector restricted to each attack class (benign -> specificity)."""
    names = np.asarray(attack_names).astype(str)
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(p_attack) >= threshold).astype(int)
    out = {}
    for c in np.unique(names):
        m = names == c
        target = 1 if y[m].mean() >= 0.5 else 0
        out[c] = float((pred[m] == target).mean())
    return out


def multiclass_metrics(true_names, pred_names) -> dict:
    """Macro-F1 / balanced accuracy over the classes present in the TEST set.
    A class never labelled gets recall 0 (it cannot be predicted) and still counts."""
    t = np.asarray(true_names).astype(str)
    p = np.asarray(pred_names).astype(str)
    labels = np.unique(t)
    return {
        "mc_macro_f1": float(f1_score(t, p, labels=labels, average="macro", zero_division=0)),
        "mc_balanced_acc": _balanced_acc(t, p, labels),
        "mc_per_class_recall": {c: float((p[t == c] == c).mean()) for c in labels},
    }


def _balanced_acc(t, p, labels) -> float:
    """Mean recall over TEST classes. (sklearn warns when predictions include classes absent
    from the test set - normal here, e.g. a class seen only in the pool.)"""
    return float(np.mean([(p[t == c] == c).mean() for c in labels]))
