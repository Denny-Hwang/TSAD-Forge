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
| Runs | **35,259**, 0 failed | One run = one (detector, entity, seed). Deterministic detectors have seed 0 only; IForest has seeds 0–2. | `MANIFEST.json` → `counts.runs`, `counts.failures` |
| Entities with a run | **1,533** | One entity = one series, channel set, machine or file of a dataset. | distinct (dataset, channel) in `results.parquet` |
| Entities with a defined VUS-PR | **1,521** | 12 entities have no anomalous sample in the test split (e.g. NAB "no anomaly" series, TSB-AD series whose anomaly lies in train), so VUS-PR is undefined and they are left out of every ranking. | metric `vus_pr` rows |
| **Evaluated series** (headline) | **1,152** | The 1,521 minus **369** TSB-AD series that are exact value copies of a standalone entity. Each underlying series is counted once; the standalone copy with its official split is kept. A lower bound on the overlap (exact matches only). | [methodology](methodology.md#counting-each-underlying-series-once-full-profile), `benchmarks/dataset_overlap.json` |
| Source datasets | **30** | Groups used for the macro mean: a TSB-AD file belongs to the dataset named in its file name (YAHOO, WSD, UCR, ...). Several groups have very few series. | `tsad_forge/runner/aggregation.py` |
| Metric rows | 490,866 | One row = one (run, metric). Not a count of experiments. | `MANIFEST.json` → `counts.metric_rows` |
| Learning track | **10** chapters | `docs/learn/ch01`–`ch10`, each with an English and a Korean page and one notebook. | `docs/learn/`, `notebooks/` |

## What is deliberately not a headline

- **Standalone + TSB-AD entity totals.** Adding the TSB-AD series to the standalone ones counts
  the same series twice (see 1,152 above).
- **Anything about newer generations beating older ones.** The snapshot has no Gen 3–5 rows.
- **Per-model scores without an aggregation.** A rank depends on how entities are pooled; the
  [rank-robustness table](leaderboard/full.md) lists the spread.

## Refreshing

When a new snapshot is published: update the snapshot name and date above, regenerate the
leaderboard (`tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json`),
re-run `scripts/check_dataset_overlap.py` if datasets changed, and regenerate the README figure
(`scripts/make_readme_figure.py`).
