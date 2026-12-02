"""Selection x budget x learner x seed runner.

For each (dataset, variant):
  * build the PoolView once (one row per duplicate group, pool-fitted embedding);
  * budget 0: the one-class arm, once per seed;
  * for each strategy x budget x seed: select ONCE, then train every learner on the
    same labelled set (so learner comparisons are paired);
  * append one JSON line per run to results/<exp>/runs.jsonl and one per selection to
    selections.jsonl. Re-running skips finished runs (resume after a crash or a
    closed laptop lid), so you can launch it in chunks.

Seeds: the selection seed depends on (dataset, variant, strategy, budget, seed);
the learner seed on (dataset, variant, seed, learner). Strategies therefore never
share or shift each other's random streams.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import interim_dir, processed_dir, results_dir
from .data import feature_matrix, load_schema
from .evaluation.metrics import binary_metrics, multiclass_metrics, per_class_recall
from .learners import fit_predict_multiclass, fit_predict_proba
from .oneclass import fit_score
from .selectors import build_pool_view, get_selector
from .split import load_split
from .utils import Timer, derive_seed, env_info, git_commit, make_rng, save_json


def _run_key(**k) -> str:
    return "|".join(f"{a}={k[a]}" for a in sorted(k))


def _done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with path.open() as f:
        for line in f:
            try:
                keys.add(json.loads(line)["run_key"])
            except Exception:
                pass  # a half-written last line after a crash is simply redone
    return keys


def _append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, default=_jd) + "\n")


def _jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _per_class_at_fpr(names, y, s, fpr=0.01) -> dict:
    """Binary detector's recall per attack class at the operating point with 1% FPR on benign test flows."""
    ben = s[y == 0]
    if ben.size == 0:
        return {}
    thr = np.quantile(ben, 1 - fpr)
    if np.ptp(s) == 0:  # constant score: nothing can be flagged at a 1% FPR
        thr = np.inf
    names = np.asarray(names).astype(str)
    return {c: float((s[names == c] > thr).mean()) for c in np.unique(names[y == 1])}


def _seen_unseen_recall(names, y, s, seen: set, fpr=0.01) -> dict:
    """Attack recall at 1% FPR, separately for attack classes present / absent in the pool.
    Separates 'selection found the class' from 'the detector generalised to a new class'."""
    names = np.asarray(names).astype(str)
    ben = s[y == 0]
    thr = np.inf if (ben.size == 0 or np.ptp(s) == 0) else np.quantile(ben, 1 - fpr)
    att = y == 1
    seen_m = att & np.isin(names, list(seen))
    unseen_m = att & ~np.isin(names, list(seen))
    return {
        "recall_at_1pct_fpr_seen_classes": float((s[seen_m] > thr).mean()) if seen_m.any() else float("nan"),
        "recall_at_1pct_fpr_unseen_classes": float((s[unseen_m] > thr).mean()) if unseen_m.any() else float("nan"),
        "test_attack_frac_unseen": float(unseen_m.sum() / max(att.sum(), 1)),
    }


def run_experiment(cfg: dict, exp_name: str | None = None, datasets=None, variants=None, max_minutes: float | None = None):
    ec = cfg["experiment"]
    exp_name = exp_name or ec["name"]
    out = results_dir(cfg, exp_name)
    runs_path, sel_path = out / "runs.jsonl", out / "selections.jsonl"
    done = _done_keys(runs_path)
    save_json({"config": {k: v for k, v in cfg.items() if not k.startswith("_")},
               "config_hash": cfg["_config_hash"], "git_commit": git_commit(), "env": env_info(),
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}, out / f"manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    t_start = time.time()
    seeds = list(range(int(ec["seeds"])))
    tasks = ec.get("tasks", ["binary"])
    caps = ec.get("learner_test_cap") or {}
    sel_params = ec.get("selector_params") or {}
    P = cfg["project_seed"]

    for ds in datasets or ec["datasets"]:
        schema = load_schema(interim_dir(cfg, ds))
        feats, label, attack, tcol = schema["model_features"], schema["label"], schema["attack"], schema["time_cols"][0]
        drop = [f for f in (ec.get("drop_features") or []) if f in feats]
        if drop:  # feature ablation: removed from selection AND learning; duplicate groups unchanged
            feats = [f for f in feats if f not in drop]
            print(f"[runner] ablation: dropping {drop}", flush=True)
        for variant in variants or ec["variants"]:
            # "<base>@a05" = the base split with its pool re-drawn to 5% attack groups ("b01": 1% benign)
            base_variant, ratio = variant.split("@") if "@" in variant else (variant, None)
            pdir = processed_dir(cfg, ds, base_variant)
            pool, test, man = load_split(pdir)
            lmode = ec.get("label_mode", "earliest")
            with Timer() as t:
                pv = build_pool_view(pool, feats, label, attack, tcol, ec.get("selector_space"), label_mode=lmode)
                if ratio:
                    pool = _ratio_pool(pool, pv, ratio, int(ec.get("ratio_pool_groups", 20000)),
                                       make_rng(P, "ratio-pool", ds, variant))
                    pv = build_pool_view(pool, feats, label, attack, tcol, ec.get("selector_space"), label_mode=lmode)
            print(f"\n=== {ds}/{variant}: pool {len(pool):,} rows -> {pv.n_groups:,} groups "
                  f"({pv.y_oracle.mean():.3f} attack); test {len(test):,}  [{t.seconds:.1f}s]", flush=True)
            Xte = feature_matrix(test, feats)
            yte = test[label].to_numpy().astype(int)
            ate = test[attack].astype(str).to_numpy()
            # fixed nested test subsample for slow learners (same rows for every run)
            perm = make_rng(P, "test-cap", ds, variant).permutation(len(test))
            base = {"dataset": ds, "variant": variant, "config_hash": cfg["_config_hash"]}

            pool_classes = set(np.unique(pv.attack_oracle))

            def evaluate(rec, scores, thr=0.5, test_idx=None):
                ti = slice(None) if test_idx is None else test_idx
                rec.update(binary_metrics(yte[ti], scores, threshold=thr))
                rec.update(_seen_unseen_recall(ate[ti], yte[ti], scores, pool_classes))
                rec["per_class_recall_at_1pct_fpr"] = _per_class_at_fpr(ate[ti], yte[ti], scores)
                rec["per_class_recall_at_thr"] = per_class_recall(ate[ti], yte[ti], scores, thr)

            # ---------- budget 0: one-class arm ----------
            for det in ec.get("oneclass", []):
                for seed in seeds:
                    key = _run_key(**base, strategy="oneclass", learner=det, budget=0, seed=seed, task="binary")
                    if key in done:
                        continue
                    with Timer() as tm:
                        s, thr, info = fit_score(det, pv, Xte, derive_seed(P, "oneclass", ds, variant, det, seed))
                    rec = {**base, "run_key": key, "strategy": "oneclass", "learner": det, "budget": 0,
                           "seed": seed, "task": "binary", "fit_seconds": round(tm.seconds, 2), **info}
                    evaluate(rec, s, thr)
                    _append(runs_path, rec)
                    done.add(key)
                print(f"  oneclass {det:18s} done", flush=True)

            # ---------- strategies x budgets x seeds ----------
            for strat in ec["strategies"]:
                for budget in ec["budgets"]:
                    for seed in seeds:
                        keys = {(ln, task): _run_key(**base, strategy=strat, learner=ln, budget=budget, seed=seed, task=task)
                                for ln in ec["learners"] for task in tasks}
                        if all(k in done for k in keys.values()):
                            continue
                        if max_minutes and (time.time() - t_start) / 60 > max_minutes:
                            print(f"\n[runner] time limit reached ({max_minutes} min); re-run to resume.")
                            return out
                        sel = get_selector(strat, **sel_params.get(strat, {}))
                        rng = make_rng(P, "select", ds, variant, strat, budget, seed)
                        try:
                            with Timer() as ts:
                                idx = sel.select(pv, int(budget), rng)
                        except Exception as e:  # one failing selector must not abort the whole grid
                            _append(out / "failures.jsonl", {**base, "strategy": strat, "budget": budget, "seed": seed,
                                                              "error": f"{type(e).__name__}: {e}"})
                            print(f"  !! {strat} B={budget} seed={seed} failed: {type(e).__name__}: {e}", flush=True)
                            continue
                        assert len(np.unique(idx)) == len(idx) == min(int(budget), pv.n_groups), "selector broke the budget"
                        y_l, a_l = pv.y_oracle[idx], pv.attack_oracle[idx]
                        sel_info = {
                            "n_selected": int(len(idx)),
                            "n_attack_selected": int(y_l.sum()),
                            "n_classes_selected": int(np.unique(a_l).size),
                            "n_attack_classes_selected": int(np.unique(a_l[y_l == 1]).size),
                            "pool_rows_covered": int(pv.sizes[idx].sum()),
                            "select_seconds": round(ts.seconds, 2),
                        }
                        extra = {}
                        if hasattr(sel, "last_fallback_rounds"):
                            extra["margin_fallback_rounds"] = sel.last_fallback_rounds
                        if hasattr(sel, "last_n_final"):  # CLAIRE layer sizes
                            extra.update(claire_layer1=sel.last_n_layer1, claire_final=sel.last_n_final,
                                         claire_seed=sel.last_seed_size)
                        if hasattr(sel, "last_tries"):
                            extra["random_both_tries"] = sel.last_tries
                        if getattr(sel, "last_delta", None) is not None:
                            extra["probcover_delta"] = sel.last_delta
                            extra["probcover_delta_shrinks"] = getattr(sel, "last_delta_shrinks", 0)
                            extra["probcover_degenerate"] = getattr(sel, "last_degenerate", False)
                        _append(sel_path, {**base, "strategy": strat, "budget": budget, "seed": seed, **sel_info, **extra,
                                           "classes": pd.Series(a_l).value_counts().to_dict(),
                                           "group_ids": [str(g) for g in pv.group_ids[idx]]})
                        Xl = pv.X[idx]
                        for ln in ec["learners"]:
                            ti = perm[: int(caps[ln])] if ln in caps and int(caps[ln]) < len(test) else None
                            Xt = Xte if ti is None else Xte[ti]
                            lseed = derive_seed(P, "learner", ds, variant, seed, ln)
                            for task in tasks:
                                key = keys[(ln, task)]
                                if key in done:
                                    continue
                                rec = {**base, "run_key": key, "strategy": strat, "learner": ln, "budget": budget,
                                       "seed": seed, "task": task, **sel_info, **extra}
                                with Timer() as tm:
                                    if task == "binary":
                                        p, info = fit_predict_proba(ln, Xl, y_l, Xt, lseed)
                                        rec.update(info)
                                        evaluate(rec, p, 0.5, ti)
                                    else:
                                        pred = fit_predict_multiclass(ln, Xl, a_l, Xt, lseed)
                                        rec.update(multiclass_metrics(ate if ti is None else ate[ti], pred))
                                rec["fit_seconds"] = round(tm.seconds, 2)
                                _append(runs_path, rec)
                                done.add(key)
                    print(f"  {strat:18s} B={budget:<4d} done  ({(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)
    return out


def _ratio_pool(pool: pd.DataFrame, pv, ratio: str, n_groups: int, rng) -> pd.DataFrame:
    """Controlled class balance (reviewer request, 8 Nov 2026): keep the base pool's flows but
    re-draw a fixed number of distinct groups so that attacks ("a05" = 5%) or benign ("b01" = 1%)
    make up the given share. Attack groups are drawn uniformly, so the attack-class mix of the
    base pool is kept. The test set is untouched."""
    from .data import GID

    kind, pct = ratio[0], float(ratio[1:]) / 100.0
    att, ben = pv.group_ids[pv.y_oracle == 1], pv.group_ids[pv.y_oracle == 0]
    n_att = round(n_groups * pct) if kind == "a" else n_groups - round(n_groups * pct)
    n_ben = n_groups - n_att
    scale = min(1.0, att.size / max(n_att, 1), ben.size / max(n_ben, 1))
    n_att, n_ben = int(n_att * scale), int(n_ben * scale)
    keep = np.concatenate([rng.choice(att, n_att, replace=False), rng.choice(ben, n_ben, replace=False)])
    print(f"[ratio {ratio}] {n_att:,} attack + {n_ben:,} benign groups", flush=True)
    return pool[np.isin(pool[GID].to_numpy(np.uint64), keep)].reset_index(drop=True)


def _read_jsonl(path: Path) -> pd.DataFrame:
    """Tolerant JSONL reader: a line cut short by a killed process is skipped, not fatal."""
    recs = []
    with Path(path).open() as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame.from_records(recs)


def load_runs(out_dir: Path) -> pd.DataFrame:
    return _read_jsonl(out_dir / "runs.jsonl").drop_duplicates("run_key", keep="last").reset_index(drop=True)


def load_selections(out_dir: Path) -> pd.DataFrame:
    return _read_jsonl(out_dir / "selections.jsonl")
