"""Reviewer request (8 Nov 2026): extra metrics for the key configurations, and the data for
test-set bootstrap CIs where the rare class is tiny (BoT-IoT: 84-280 benign test flows).

Re-runs selection + learner with exactly the seeds of the main runner, so every run here is the
same run as in results/full_study (or results/claire_run); the stored ROC-AUC is recomputed as a
check. Per run it writes:
  roc_auc, balanced_accuracy (threshold 0.5), attack_recall, benign_recall,
  precision_at_recall90 (attack positive), and
  benign_auc_contrib: for every benign test flow, the share of attack test flows scored above it
  (ties count 1/2). ROC-AUC is the mean of this vector, so resampling benign flows gives a
  test-set bootstrap without storing all 300,000 scores. Stored only where benign test flows
  are fewer than 1,000 (BoT-IoT).

    python scripts/07_extra_metrics.py --config configs/full.yaml
Resumable: finished runs are skipped.
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

from csids.config import load_config, processed_dir, interim_dir, results_dir
from csids.data import feature_matrix, load_schema
from csids.learners import fit_predict_proba
from csids.selectors import build_pool_view, get_selector
from csids.split import load_split
from csids.utils import derive_seed, make_rng

STRATEGIES = ["dedup_random", "typiclust", "kcenter", "claire"]
BUDGETS = [10, 50]
LEARNER = "rf"


def benign_contrib(y, s):
    att = np.sort(s[y == 1])
    ben = s[y == 0]
    lo = np.searchsorted(att, ben, side="left")
    hi = np.searchsorted(att, ben, side="right")
    return ((att.size - hi) + 0.5 * (hi - lo)) / att.size


def metrics(y, s):
    pred = (s >= 0.5).astype(int)
    ar = float((pred[y == 1] == 1).mean())
    br = float((pred[y == 0] == 0).mean())
    out = {"attack_recall": ar, "benign_recall": br, "balanced_accuracy": (ar + br) / 2}
    if np.ptp(s) == 0:
        out.update(roc_auc=0.5, precision_at_recall90=float(y.mean()))
    else:
        out["roc_auc"] = float(roc_auc_score(y, s))
        p, r, _ = precision_recall_curve(y, s)
        out["precision_at_recall90"] = float(p[r >= 0.9].max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--datasets", nargs="+", default=["nf_ton_iot_v3", "nf_unsw_nb15_v3", "nf_bot_iot_v3"])
    ap.add_argument("--variants", nargs="+", default=["full", "classtemporal", "arrival_6h", "arrival_24h"])
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ec, P = cfg["experiment"], cfg["project_seed"]
    sel_params = ec.get("selector_params") or {}
    out = results_dir(cfg, "extra_metrics")
    path = out / "rows.jsonl"
    done = set()
    if path.exists():
        for line in path.open():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    t0 = time.time()
    for ds in a.datasets:
        schema = load_schema(interim_dir(cfg, ds))
        feats, label, attack, tcol = schema["model_features"], schema["label"], schema["attack"], schema["time_cols"][0]
        for variant in a.variants:
            pool, test, _ = load_split(processed_dir(cfg, ds, variant))
            pv = build_pool_view(pool, feats, label, attack, tcol, ec.get("selector_space"))
            Xte = feature_matrix(test, feats)
            yte = test[label].to_numpy().astype(int)
            keep_contrib = (yte == 0).sum() < 1000
            print(f"=== {ds}/{variant}: {pv.n_groups:,} groups, test benign {int((yte == 0).sum()):,}", flush=True)
            for strat in a.strategies:
                for budget in BUDGETS:
                    for seed in range(int(ec["seeds"])):
                        key = f"{ds}|{variant}|{strat}|{budget}|{seed}"
                        if key in done:
                            continue
                        sel = get_selector(strat, **sel_params.get(strat, {}))
                        idx = sel.select(pv, budget, make_rng(P, "select", ds, variant, strat, budget, seed))
                        s, _ = fit_predict_proba(LEARNER, pv.X[idx], pv.y_oracle[idx], Xte,
                                                 derive_seed(P, "learner", ds, variant, seed, LEARNER))
                        rec = {"key": key, "dataset": ds, "variant": variant, "strategy": strat, "budget": budget,
                               "seed": seed, "learner": LEARNER, "n_attack_selected": int(pv.y_oracle[idx].sum()),
                               **metrics(yte, s)}
                        if keep_contrib:
                            rec["benign_auc_contrib"] = [round(float(v), 6) for v in benign_contrib(yte, s)]
                        with path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                        done.add(key)
                    print(f"  {strat:14s} B={budget:<3d} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
