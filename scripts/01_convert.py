"""Day 1: convert raw NetFlow v3 CSVs to parquet (chunked, float32, identifiers dropped).

    python scripts/01_convert.py --config configs/pilot.yaml --datasets nf_ton_iot_v3 nf_unsw_nb15_v3
"""
import argparse

from csids.config import dataset_csv, interim_dir, load_config
from csids.data import convert_csv
from csids.utils import Timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in a.datasets or list(cfg["datasets"]):
        with Timer() as t:
            s = convert_csv(dataset_csv(cfg, name), interim_dir(cfg, name), cfg, overwrite=a.overwrite)
        print(f"\n== {name}: {s['n_rows']:,} rows, {len(s['model_features'])} model features "
              f"({t.seconds/60:.1f} min)")
        print(f"   identifiers dropped : {s['identifiers_dropped']}")
        if s["identifiers_not_found"]:
            print(f"   identifiers NOT found (check names!): {s['identifiers_not_found']}")
        print(f"   labels              : {s['label_counts']}")
        print(f"   classes             : {s['attack_counts']}")
        if s["coerced_to_nan"]:
            print(f"   non-numeric values coerced to NaN: {s['coerced_to_nan']}")
        if s["inf_counts_replaced_by_nan"]:
            print(f"   +/-inf replaced by NaN: {s['inf_counts_replaced_by_nan']}")


if __name__ == "__main__":
    main()
