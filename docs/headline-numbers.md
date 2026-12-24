# Headline numbers: definitions and counting rules

Every number quoted in the README or on the leaderboard pages is defined here: what is
counted, what is not, the date, and where to recompute it. Numbers are a **dated snapshot**;
do not add them across rows, and do not relabel them.

Snapshot: `results-full-cpu-20261124` (results dated 2026-11-24, commits `112d4d6` and
`725bbd6`). Manifest: [release page](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124).

| Number | Value | Counting rule | Recompute |
|---|---:|---|---|
| Registered detectors | **42** names | Names in the model registry, including variants (`mamba_tsad_faithful`/`fixed`, `timesfm`, `timesfm3`, `timesfm3_ci`, `timesfm3_prob`) and the `dummy` baseline. Not 42 independent methods. README says "40+". | `tsad-forge list models` |
| Detectors in the snapshot | **21** | Gen 0–2 only (CPU part of `configs/full.yaml`). Gen 3–5 are not in it. | `MANIFEST.json` → `counts.models` |
| Dataset loaders | **14** | Registered real-data loaders; 3 of them (SWaT, WADI, Yahoo S5) are access-restricted and load only from local files. The synthetic generator is not counted. | `tsad-forge list datasets` |
| Datasets in the snapshot | **11** | Datasets with at least one run: TSB-AD-U, TSB-AD-M, UCR, NAB, SMAP, MSL, SMD, SKAB, MGAB, PSM, MBA. | `MANIFEST.json` → `counts.datasets` |
| Runs (published) | **19,780**, 0 failed | One run = one (detector, entity, seed). Deterministic detectors have seed 0 only; IForest has seeds 0–2. The local full run had 35,259; the 15,479 runs of sources without a documented license were not published (license gate). | `MANIFEST.json` → `counts.runs`, `counts.failures` |
| Entities with a run | **860** | One entity = one series, channel set, machine or file of a dataset. | distinct (dataset, channel) in `results.parquet` |
| Entities with a defined VUS-PR | **854** | 6 entities have no anomalous sample in the test split (e.g. NAB "no anomaly" series, TSB-AD series whose anomaly lies in train), so VUS-PR is undefined and they are left out of every ranking. | metric `vus_pr` rows |
| Left out: license gate | **667** | Of the 1,521 entities with a defined VUS-PR in the local run, TSB-AD series from source datasets without a license documented in this repository (YAHOO 254, WSD 111, Exathlon 59, SVDB 51, OPPORTUNITY 37, GHL 25, MITDB 21, ... SWaT 3). Excluded until each license is verified; not part of the published snapshot. | `LICENSE_VERIFIED_TSB_SOURCES` in `tsad_forge/runner/aggregation.py` |
| Left out: duplicates | **369** | Of the remaining TSB-AD series, those that are exact value copies of a standalone entity. Each underlying series is counted once; the standalone copy with its official split is kept. A lower bound (exact matches only). | [methodology](methodology.md#counting-once), `benchmarks/dataset_overlap.json` |
| **Evaluated series** (headline) | **485** | 854 − 369 (= 1,521 − 667 − 369 in the local run). | `tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json` |
| Independent units | **377** | The 485 series after averaging UCR copies of one recording (original, `DISTORTED`, `NOISE`) into one unit: 250 UCR series are 142 independent units. Used for every mean, rank, interval and test since v0.4. | `tsad_forge/data/ucr_families.json`; `--no-variant-families` counts 485 |
| Source datasets | **9** | Groups used for the macro mean: UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA (the few kept TSB-AD series join the group of their source). Two groups (PSM, MBA) are a single series each. | `tsad_forge/runner/aggregation.py` |
| Metric rows | 275,540 | One row = one (run, metric). Not a count of experiments. | `MANIFEST.json` → `counts.metric_rows` |
| Learning track | **10** chapters | `docs/learn/ch01`–`ch10`, each with an English and a Korean page and one notebook. | `docs/learn/`, `notebooks/` |

## Under review: 369 duplicates and 485 series {#under-review}

Read 485 as an **upper bound**. The duplicate search behind the 369 gave up on signals that repeat
one value thousands of times, and 27 of the 28 TSB-AD series still in the 485 look like copies of
a standalone entity: 9 with equal values, 15 with the same length, labels and change points, and 3
that are likely but not confirmed. The search is fixed in `scripts/check_dataset_overlap.py`;
`benchmarks/dataset_overlap.json` and every number on this page are unchanged until it has been
re-run on the full data. If all 27 are confirmed, 458 series remain. `sub_knn` and `ewma` stay 1st
and 2nd by macro VUS-PR, while places 3 to 10 change order
([details](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/reports/frozen_stretches_20261224.md)).

## What is deliberately not a headline

- **Standalone + TSB-AD entity totals.** Adding the TSB-AD series to the standalone ones counts
  the same series twice (see 485 above).
- **The size of the TSB-AD archive.** Most of it is excluded by the license gate, so this benchmark
  is not a TSB-AD reproduction and its numbers are not comparable with the TSB-AD paper's.
- **Anything about newer generations beating older ones.** The snapshot has no Gen 3–5 rows.
- **Per-model scores without an aggregation.** A rank depends on how entities are pooled; the
  [rank-robustness table](leaderboard/full.md) lists the spread.

## Refreshing

When a new snapshot is published: update the snapshot name and date above, regenerate the
leaderboard (`tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json`),
re-run `scripts/check_dataset_overlap.py` if datasets changed, and regenerate the README figure
(`scripts/make_readme_figure.py`).
