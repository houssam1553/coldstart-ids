"""Day 6-7: statistics, figures and the pre-registered GO/STOP decision.

    python scripts/06_analyse.py --config configs/pilot.yaml

Writes into results/<experiment>/:
  runs.csv                 every run, flat (per-class dicts as JSON strings)
  summary.csv              mean/std per strategy x budget
  stats_vs_dedup_random.csv  paired Wilcoxon + BH + effect sizes
  crossover.csv            first budget at which supervision beats each one-class detector
  decision.json / decision.md
  figures/*.png
"""
import argparse
import json

from csids.config import load_config, results_dir
from csids.decision import decide, to_markdown
from csids.experiment import load_runs, load_selections
from csids.plots import coverage_plot, gain_plot, learning_curve
from csids.stats import crossover_budget, paired_tests, summary_table
from csids.utils import load_json, save_json

BIN_METRICS = ["pr_auc_attack", "pr_auc_benign", "recall_at_1pct_fpr", "recall_at_1pct_fpr_seen_classes",
               "recall_at_1pct_fpr_unseen_classes", "macro_f1", "roc_auc"]
MC_METRICS = ["mc_macro_f1", "mc_balanced_acc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--name", default=None, help="results folder (default: experiment.name); use one per ablation")
    ap.add_argument("--decision-variant", default=None, help="variant the GO/STOP rule reads (default: config)")
    ap.add_argument("--drop-features", nargs="+", default=None, help="feature ablation, e.g. MIN_TTL MAX_TTL")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.name:
        cfg["experiment"]["name"] = a.name
    if a.drop_features:
        cfg["experiment"]["drop_features"] = a.drop_features
    if a.decision_variant:
        cfg["decision"]["variant"] = a.decision_variant
    ec = cfg["experiment"]
    out = results_dir(cfg, ec["name"])
    fig = results_dir(cfg, ec["name"], "figures")

    runs = load_runs(out).drop_duplicates("run_key", keep="last")
    flat = runs.copy()
    for c in flat.columns:
        if flat[c].map(lambda x: isinstance(x, dict)).any():
            flat[c] = flat[c].map(lambda x: json.dumps(x) if isinstance(x, dict) else x)
    flat.to_csv(out / "runs.csv", index=False)
    metrics = [m for m in BIN_METRICS + MC_METRICS if m in runs]
    summary_table(runs, metrics).to_csv(out / "summary.csv", index=False)

    stats = paired_tests(runs, metrics)
    stats.to_csv(out / "stats_vs_dedup_random.csv", index=False)
    crossover = [crossover_budget(runs, m, d) for m in ("pr_auc_attack", "pr_auc_benign") for d in ec.get("oneclass", [])]
    if crossover:
        import pandas as pd

        pd.concat(crossover).to_csv(out / "crossover.csv", index=False)

    sel = load_selections(out)
    pm = ec["primary_metric"]
    for (ds, v), _ in runs.groupby(["dataset", "variant"]):
        metric = pm.get(ds, pm["default"])
        for ln in ec["learners"]:
            for m in dict.fromkeys([metric, "recall_at_1pct_fpr", "pr_auc_attack", "pr_auc_benign"]):
                learning_curve(runs, ds, v, ln, m, fig / f"curve_{ds}_{v}_{ln}_{m}.png")
            gain_plot(stats, ds, v, ln, metric, fig / f"gain_{ds}_{v}_{ln}_{metric}.png", cfg["decision"]["min_gain"])
            if "multiclass" in ec.get("tasks", []):
                learning_curve(runs, ds, v, ln, "mc_macro_f1", fig / f"curve_{ds}_{v}_{ln}_mc_macro_f1.png", task="multiclass")
        man = load_json(cfg["_paths"]["processed_dir"] / ds / v / "manifest.json")
        n_attack_classes = sum(1 for p in man["class_presence"] if p["pool_rows"] > 0 and p["class"].lower() != "benign")
        coverage_plot(sel, n_attack_classes, ds, v, fig / f"coverage_{ds}_{v}.png")

    v = decide(stats, runs, cfg)
    save_json(v, out / "decision.json")
    md = to_markdown(v)
    (out / "decision.md").write_text(md)
    print(md)
    print(f"\nfigures in {fig}")


if __name__ == "__main__":
    main()
