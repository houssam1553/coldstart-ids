"""Day 2: protocol-inflation sanity check (timestamps x random split x duplicates).

    python scripts/04_sanity_timestamps.py --config configs/pilot.yaml --datasets nf_ton_iot_v3 nf_unsw_nb15_v3
"""
import argparse

import pandas as pd

from csids.config import interim_dir, load_config, results_dir
from csids.sanity import inflation_table, run_timestamp_inflation, summarise
from csids.utils import env_info, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = results_dir(cfg, "sanity")
    for name in a.datasets or list(cfg["datasets"]):
        res = run_timestamp_inflation(interim_dir(cfg, name), cfg, name)
        res.to_csv(out / f"{name}_runs.csv", index=False)
        summarise(res).to_csv(out / f"{name}_summary.csv", index=False)
        pd.set_option("display.width", 200, "display.max_columns", 20)
        for metric in ("pr_auc_attack", "pr_auc_benign", "recall_at_1pct_fpr"):
            t = inflation_table(res, metric)
            t.to_csv(out / f"{name}_inflation_{metric}.csv", index=False)
            print(f"\n== {name}: mean {metric} by protocol cell")
            print(t.round(4).to_string(index=False))
        save_json({"config_hash": cfg["_config_hash"], "env": env_info()}, out / f"{name}_meta.json")


if __name__ == "__main__":
    main()
