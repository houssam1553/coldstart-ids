"""Day 1: chronological, duplicate-aware pool/test split (full + arrival-constrained variants).

    python scripts/02_split.py --config configs/pilot.yaml --datasets nf_ton_iot_v3 nf_unsw_nb15_v3
"""
import argparse

from csids.config import interim_dir, load_config, processed_dir
from csids.split import materialise_split, variant_names
from csids.utils import Timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None, help="default: full + all arrival windows")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in a.datasets or list(cfg["datasets"]):
        for v in a.variants or variant_names(cfg):
            with Timer() as t:
                m = materialise_split(interim_dir(cfg, name), processed_dir(cfg, name, v), cfg, name, v)
            print(f"\n== {name} / {v}  ({t.seconds:.0f}s)")
            print(f"   pool  : {m['pool_rows']:,} rows, {m['pool_unique_groups']:,} distinct vectors, "
                  f"attack frac {m['pool_attack_fraction']:.3f}  (region {m['pool_region_rows']:,} rows)")
            print(f"   test  : {m['test_rows']:,} rows, attack frac {m['test_attack_fraction']:.3f}; "
                  f"{m['test_half_frac_dup_of_pool_half']:.1%} of the test half were duplicates of pool-half vectors")
            print(f"   label-conflicting vectors: {m['label_conflicting_groups']:,} groups / {m['label_conflicting_rows']:,} rows")
            if m["classes_in_test_absent_from_pool"]:
                print(f"   !! classes in test but NOT in pool: {m['classes_in_test_absent_from_pool']}")
            if m["classes_in_pool_absent_from_test"]:
                print(f"   !! classes in pool but NOT in test: {m['classes_in_pool_absent_from_test']}")


if __name__ == "__main__":
    main()
