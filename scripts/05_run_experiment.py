"""Day 5: run strategies x budgets x learners x seeds (+ the one-class arm). Resumable.

    python scripts/05_run_experiment.py --config configs/pilot.yaml
    python scripts/05_run_experiment.py --config configs/pilot.yaml --datasets nf_unsw_nb15_v3 --max-minutes 45

Stop it any time (Ctrl-C, lid closed); running it again continues where it stopped.
"""
import argparse

from csids.config import load_config
from csids.experiment import run_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--name", default=None, help="results folder (default: experiment.name); use one per ablation")
    ap.add_argument("--drop-features", nargs="+", default=None, help="feature ablation, e.g. MIN_TTL MAX_TTL")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this long")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.name:
        cfg["experiment"]["name"] = a.name
    if a.drop_features:
        cfg["experiment"]["drop_features"] = a.drop_features
    out = run_experiment(cfg, datasets=a.datasets, variants=a.variants, max_minutes=a.max_minutes)
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
