"""Day 1-2: timeline, duplicate structure and time-proxy features per dataset.

    python scripts/03_diagnostics.py --config configs/pilot.yaml --datasets nf_ton_iot_v3 nf_unsw_nb15_v3
"""
import argparse
import json

from csids.config import interim_dir, load_config, processed_dir, results_dir
from csids.diagnostics import run_diagnostics
from csids.utils import load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in a.datasets or list(cfg["datasets"]):
        man = processed_dir(cfg, name, "full") / "manifest.json"
        t_cut = load_json(man)["t_cut"] if man.exists() else None
        s = run_diagnostics(interim_dir(cfg, name), results_dir(cfg, "diagnostics", name), cfg, name, t_cut)
        print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
