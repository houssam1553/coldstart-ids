#!/bin/sh
# Full study, one dataset at a time, everything resumable. Usage (from anywhere):
#   sh scripts/run_full_study.sh nf_bot_iot_v3
#   sh scripts/run_full_study.sh ablations nf_ton_iot_v3
# Each step skips work that is already done (conversion, finished runs), so re-running
# after a stop continues where it left off.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
P="$ROOT/.venv/bin/python"; S="$ROOT/scripts"; C="$ROOT/configs/full.yaml"
cd "$ROOT"

if [ "$1" = "ablations" ]; then
  DS="$2"
  C="$ROOT/configs/ablation.yaml"   # lighter grid: RF, binary, 10 seeds, core strategies
  # duplicates kept and a second pool draw: new splits, same test logic
  "$P" "$S/02_split.py" --config "$C" --datasets "$DS" --variants classtemporal_keepdup classtemporal_pool1
  "$P" "$S/05_run_experiment.py" --config "$C" --datasets "$DS" --variants classtemporal_keepdup classtemporal_pool1 --name ablation_splits
  "$P" "$S/05_run_experiment.py" --config "$C" --datasets "$DS" --variants classtemporal full --name ablation_no_ttl --drop-features MIN_TTL MAX_TTL
  "$P" "$S/05_run_experiment.py" --config "$C" --datasets "$DS" --variants classtemporal full --name ablation_no_dstport --drop-features L4_DST_PORT
  exit 0
fi

for DS in "$@"; do
  "$P" "$S/01_convert.py" --config "$C" --datasets "$DS"
  [ -f "$ROOT/data/processed/$DS/full/manifest.json" ] || "$P" "$S/02_split.py" --config "$C" --datasets "$DS"
  for V in classtemporal arrival_6h arrival_24h; do
    [ -f "$ROOT/data/processed/$DS/$V/manifest.json" ] || "$P" "$S/02_split.py" --config "$C" --datasets "$DS" --variants "$V"
  done
  [ -f "$ROOT/results/diagnostics/$DS/summary.json" ] || "$P" "$S/03_diagnostics.py" --config "$C" --datasets "$DS"
  [ -f "$ROOT/results/sanity/${DS}_summary.csv" ] || "$P" "$S/04_sanity_timestamps.py" --config "$C" --datasets "$DS"
  "$P" "$S/05_run_experiment.py" --config "$C" --datasets "$DS"
done
