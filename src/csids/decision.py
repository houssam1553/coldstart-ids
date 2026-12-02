"""Day-7 kill criterion, computed rather than eyeballed.

Pre-registered rule (from the pilot plan):
  GO   if some strategy beats dedup-random by >= min_gain (default 0.02) in mean
       primary metric at some budget <= max_budget (default 50), on either dataset,
       for some learner. The oracle and the random baselines do not count.
  STOP otherwise -> discuss a pivot.

Extra context printed with the verdict (so the decision is not made on one number):
  * whether the winning gaps also survive BH (q < 0.05) - 'strong' vs 'weak' GO;
  * the oracle's own gap: if even the class oracle cannot beat dedup-random by
    min_gain, the dataset is saturated and selection *cannot* matter there - that is
    a property of the data, not a failure of the strategies;
  * the share of degenerate (single-class) labelled sets at each budget.
"""
from __future__ import annotations

import pandas as pd


def decide(stats: pd.DataFrame, runs: pd.DataFrame, cfg: dict) -> dict:
    dc = cfg["decision"]
    pm = cfg["experiment"]["primary_metric"]
    excl = set(dc["exclude"])
    verdict = {"rule": dc, "datasets": {}}
    any_go = any_strong = False
    for ds in sorted(stats.dataset.unique()):
        metric = pm.get(ds, pm["default"])
        s = stats[(stats.dataset == ds) & (stats.metric == metric) & (stats.task == "binary")
                  & (stats.variant == dc.get("variant", "full")) & (stats.budget <= dc["max_budget"])]
        cand = s[~s.strategy.isin(excl)]
        winners = cand[cand.mean_diff >= dc["min_gain"]].sort_values("mean_diff", ascending=False)
        oracle = s[s.strategy.isin(["balanced_oracle", "stratified_oracle"])]
        r = runs[(runs.dataset == ds) & (runs.strategy == "dedup_random") & (runs.task == "binary")]
        degenerate = r.groupby("budget")["degenerate_single_class"].mean().to_dict() if "degenerate_single_class" in r else {}
        go, strong = len(winners) > 0, bool((winners.q_bh < 0.05).any()) if len(winners) else False
        any_go |= go
        any_strong |= strong
        cols = ["strategy", "learner", "budget", "baseline_mean", "strategy_mean", "mean_diff", "ci95_lo", "ci95_hi", "wins", "q_bh"]
        also = {}
        for am in dc.get("also_report", []):
            sa = stats[(stats.dataset == ds) & (stats.metric == am) & (stats.task == "binary")
                       & (stats.variant == dc.get("variant", "full")) & (stats.budget <= dc["max_budget"])
                       & ~stats.strategy.isin(excl)]
            also[am] = sa.sort_values("mean_diff", ascending=False).head(5)[cols].to_dict("records")
        verdict["datasets"][ds] = {
            "primary_metric": metric,
            "go": go,
            "strong_go_bh": strong,
            "winners": winners[cols].to_dict("records"),
            "best_non_oracle": cand.sort_values("mean_diff", ascending=False).head(5)[cols].to_dict("records"),
            "oracle_gap": oracle[["strategy", "learner", "budget", "mean_diff", "q_bh"]].to_dict("records"),
            "oracle_max_gap": float(oracle.mean_diff.max()) if len(oracle) else None,
            "dedup_random_single_class_rate": degenerate,
            "also_report": also,
        }
    verdict["overall"] = "STRONG GO" if any_strong else ("GO (not BH-significant)" if any_go else "STOP - discuss pivot")
    return verdict


def to_markdown(v: dict) -> str:
    L = [f"# Pilot decision: **{v['overall']}**", "",
         f"Rule: some non-oracle strategy beats dedup-random by >= {v['rule']['min_gain']} in the primary metric "
         f"at a budget <= {v['rule']['max_budget']} on either dataset.", ""]
    for ds, d in v["datasets"].items():
        L += [f"## {ds}  ({d['primary_metric']}) - {'GO' if d['go'] else 'no'}"
              + (" (BH-significant)" if d["strong_go_bh"] else ""), ""]
        if d["oracle_max_gap"] is not None:
            L.append(f"Oracle's best gap over dedup-random at <= budget: {d['oracle_max_gap']:+.4f}"
                     + ("  -> headroom for selection exists" if d["oracle_max_gap"] >= v["rule"]["min_gain"]
                        else "  -> little headroom: the dataset may be saturated for selection"))
        L.append(f"dedup-random single-class labelled sets, by budget: "
                 + ", ".join(f"{b}: {r:.0%}" for b, r in sorted(d["dedup_random_single_class_rate"].items())))
        L += ["", "| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |", "|---|---|---|---|---|---|---|---|---|"]
        for w in d["best_non_oracle"]:
            L.append(f"| {w['strategy']} | {w['learner']} | {w['budget']} | {w['baseline_mean']:.4f} | {w['strategy_mean']:.4f} "
                     f"| {w['mean_diff']:+.4f} | [{w['ci95_lo']:+.4f}, {w['ci95_hi']:+.4f}] | {w['wins']} | {w['q_bh']:.3g} |")
        L.append("")
        for am, rows in d.get("also_report", {}).items():
            L += [f"### Secondary metric: {am} (best gains, not part of the rule)", "",
                  "| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |", "|---|---|---|---|---|---|---|---|---|"]
            for w in rows:
                L.append(f"| {w['strategy']} | {w['learner']} | {w['budget']} | {w['baseline_mean']:.4f} | {w['strategy_mean']:.4f} "
                         f"| {w['mean_diff']:+.4f} | [{w['ci95_lo']:+.4f}, {w['ci95_hi']:+.4f}] | {w['wins']} | {w['q_bh']:.3g} |")
            L.append("")
    return "\n".join(L)
