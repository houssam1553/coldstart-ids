# coldstart-ids

Code for the paper **"Cold-start label selection for target-only IoT intrusion detection"**
(H. Zitoune, M. Boulaiche, R. Chikh, Université 20 Août 1955 Skikda).

Which 10–200 flows should an analyst label first, when a new network has no labels and
nothing from other datasets transfers? The code compares label-free selectors (dedup-random,
TypiClust, k-means centroids, k-center, ProbCover, margin) and CLAIRE against random choice on
four NetFlow v3 datasets, under a chronological, duplicate-aware protocol, with 25 seeds and
Wilcoxon + Benjamini–Hochberg statistics.

## Data

The four datasets are public and are not redistributed here. Download the CSVs of
NF-ToN-IoT-v3, NF-UNSW-NB15-v3, NF-BoT-IoT-v3 and NF-CSE-CIC-IDS2018-v3 from the
University of Queensland NetFlow v3 page (https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
and put them in `data/raw/`. Check the file names in `configs/full.yaml`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # protocol guarantees, every selector, runner + resume
```

Smoke test on generated data (about 10 minutes):

```bash
python scripts/make_synthetic.py
for s in 01_convert 02_split 03_diagnostics 04_sanity_timestamps 05_run_experiment 06_analyse; do
  python scripts/$s.py --config configs/synthetic.yaml
done
```

## Reproducing the paper

Main study, one dataset at a time (each step resumes after a stop):

```bash
sh scripts/run_full_study.sh nf_ton_iot_v3 nf_unsw_nb15_v3 nf_bot_iot_v3 nf_cse_cic_ids2018_v3
python scripts/06_analyse.py --config configs/full.yaml
```

The follow-up experiments each have their own config; run
`python scripts/05_run_experiment.py --config <config>` and then `06_analyse.py` with the same config.

| Paper part | Config | Results folder | Analysis |
|---|---|---|---|
| Protocol, duplicates, timeline | `full.yaml` | `results/diagnostics/` | `03_diagnostics.py` |
| Inflation table (usual vs strict setup) | `full.yaml` | `results/sanity/` | `04_sanity_timestamps.py` |
| Main results, CSE-CIC-IDS2018, Appendix B | `full.yaml`, `probcover_rerun.yaml` | `results/full_study/`, `results/probcover_rerun/` | `06_analyse.py` |
| Hybrids and control | `hybrids_r2.yaml` | `results/hybrids_r2/` | `06_analyse.py` |
| Why some selectors fail (class separation) | `full.yaml` | `results/separation/` | `08_separation.py` |
| Ablations: features (TTL, destination port) | `abl_full_nottl.yaml`, `abl_full_nodstport.yaml`; CSE-CIC-IDS2018: `abl_full_nottl_cic.yaml`, `abl_full_nodstport_cic.yaml` | `results/abl_full_*` | `06_analyse.py` |
| Ablations: test duplicates kept | `abl_full_splits.yaml`; CSE-CIC-IDS2018: `abl_full_splits_cic.yaml` (run `02_split.py` for the `classtemporal_keepdup` variant first) | `results/abl_full_splits*/` | `06_analyse.py` |
| Ablations: conflicting labels | `label_majority.yaml`, `label_exclude_conflicts.yaml`; CSE-CIC-IDS2018: `label_majority_cic.yaml`, `label_exclude_conflicts_cic.yaml` | `results/label_*` | `06_analyse.py` |
| Ablations: pool draws (5 draws, A/A check) | `pool_draws.yaml` | `results/pool_draws/` | `10_pool_draws.py` |
| CLAIRE and its component ablation | `claire_run.yaml`, `claire_ablation.yaml` | `results/claire_run/`, `results/claire_ablation/` | `06_analyse.py` |
| Controlled class-ratio experiment | `ratio.yaml` | `results/ratio_study/` | `06_analyse.py` |
| Benign-only detector realism | `benign_real.yaml`; CSE-CIC-IDS2018: `benign_realism_cic.yaml` | `results/benign_realism*/` | `06_analyse.py` |
| Operational metrics, BoT-IoT test CIs | `full.yaml` | `results/extra_metrics/` | `07_extra_metrics.py` |
| Mann–Whitney check of the Wilcoxon verdicts | `full.yaml` | `results/full_study/` | `09_mannwhitney_check.py` |

`results/` in this repository holds the summary files (statistics, summaries, figures,
manifests). The per-run records (`runs.jsonl`, 24 files; about 20 MB as `coldstart-ids-runs-v2.tar.gz`) are archived on Zenodo,
https://doi.org/10.5281/zenodo.24761939. Put them back under `results/<folder>/`
to re-run the analysis scripts without re-running the experiments.

Rough cost: the full grid is several days on an M-series MacBook Air; most of it is random-forest
prediction on the test sets.

## Layout

```
configs/      one YAML per experiment; every run stores the hash of its config in a manifest
scripts/      01_convert -> 02_split -> 03_diagnostics -> 04_sanity -> 05_run_experiment -> 06_analyse,
              then 07-10 for the follow-up analyses
src/csids/    data.py, split.py (the protocol), selectors/, learners/, oneclass.py,
              evaluation/metrics.py, experiment.py (runner), stats.py (Wilcoxon + BH + bootstrap)
tests/        protocol guarantees, every selector, runner + resume, variants
```

## Protocol decisions (and why)

| Decision | Reason |
|---|---|
| IPs, `L4_SRC_PORT`, `DNS_QUERY_ID` never stored | host/session identifiers; `DNS_QUERY_ID` is a random transaction id |
| `FLOW_START/END_MILLISECONDS` stored but never a feature | needed for the split; as features they encode attack schedules |
| `_gid` hashed on float64 **before** the float32 cast | float32 merges distinct large counters (> 2^24) into false duplicates |
| cut on a time value, not a row index | flows with equal timestamps never straddle the cut |
| test duplicates dropped against the whole pool **half** | no group crosses the split, and the test set is identical for every arrival variant |
| one fixed split per dataset in the main grid; seeds vary the selection and learner | pool resampling is checked separately (`pool_draws.yaml`) |
| `L4_DST_PORT` kept | it encodes the service but is a known testbed shortcut, so it is ablated |
| PR-AUC reported with attack and with benign as the positive class | on BoT-IoT (~99.7% attack) attack-positive PR-AUC is uninformative |
| selectors work in a pool-fitted space (median impute, signed log1p, z-score) | unlabelled pool statistics are available in deployment; test data never touches it |
| one selection per (strategy, budget, seed), shared by all learners | learner comparisons are paired |
| margin = dedup-random when budget <= seed size (10) | at B = 10 it is an independent random draw (an A/A check), not a separate method |
| one-class "benign" detectors use a certified-benign slice of the pool | costs no attack labels, but it is an assumption |
| `stratified_oracle` reads true classes | upper bound only |

## Citation

See `CITATION.cff`. Licence: MIT (`LICENSE`).
