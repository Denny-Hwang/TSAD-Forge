# Headline numbers: definitions and counting rules

Every number quoted in the README or on the leaderboard pages is defined here: what is
counted, what is not, the date, and where to recompute it. Numbers are a **dated snapshot**;
do not add them across rows, and do not relabel them.

Runs: evaluation protocol v0.4, 2026-12-24, commit `216f98b`, CPU. VUS-PR per series and detector:
[`benchmarks/full_v04_vus_pr.csv`](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/benchmarks/full_v04_vus_pr.csv).
The complete run files are not published as a snapshot yet. The previous runs (protocol v0.3,
2026-11-24) stay in the snapshot [`results-full-cpu-20261124`](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124); their VUS-PR values are not
comparable with the ones here ([score alignment](methodology.md#score-alignment)).

| Number | Value | Counting rule | Recompute |
|---|---:|---|---|
| Registered detectors | **42** names | Names in the model registry, including variants (`mamba_tsad_faithful`/`fixed`, `timesfm`, `timesfm3`, `timesfm3_ci`, `timesfm3_prob`) and the `dummy` baseline. Not 42 independent methods. README says "40+". | `tsad-forge list models` |
| Detectors in the full runs | **21** | Gen 0–2 only (CPU part of `configs/full.yaml`). Gen 3–5 are not in it. | `MANIFEST.json` → `counts.models` |
| Dataset loaders | **14** | Registered real-data loaders; 3 of them (SWaT, WADI, Yahoo S5) are access-restricted and load only from local files. The synthetic generator is not counted. | `tsad-forge list datasets` |
| Datasets in the full runs | **11** | Datasets with at least one run: TSB-AD-U, TSB-AD-M, UCR, NAB, SMAP, MSL, SMD, SKAB, MGAB, PSM, MBA. | `MANIFEST.json` → `counts.datasets` |
| Runs | **19,780**, 0 failed | One run = one (detector, entity, seed). Deterministic detectors have seed 0 only; IForest has seeds 0–2. The local full run had 35,259; the 15,479 runs of sources without a documented license are not used (license gate). Two of these runs, `sub_pca` and `ensemble_simple` on one TSB-AD copy of an SMD machine (`076_SMD_id_20`), first failed with "SVD did not converge" and were rerun on 2026-12-25 with a second SVD routine as a fallback (commit `5d29ee4` in the run records is a local one: the benchmark commit `216f98b` plus that fix, `1a3c135`). The series is a copy that the ranking leaves out, so no rank or mean of the main table changed. | `MANIFEST.json` → `counts.runs`, `counts.failures` |
| Entities with a run | **860** | One entity = one series, channel set, machine or file of a dataset. | distinct (dataset, channel) in `results.parquet` |
| Entities with a defined VUS-PR | **854** | 6 entities have no anomalous sample in the test split (e.g. NAB "no anomaly" series, TSB-AD series whose anomaly lies in train), so VUS-PR is undefined and they are left out of every ranking. | metric `vus_pr` rows |
| Left out: license gate | **667** | Of the 1,521 entities with a defined VUS-PR in the local run, TSB-AD series from source datasets without a license documented in this repository (YAHOO 254, WSD 111, Exathlon 59, SVDB 51, OPPORTUNITY 37, GHL 25, MITDB 21, ... SWaT 3). Excluded until each license is verified. | `LICENSE_VERIFIED_TSB_SOURCES` in `tsad_forge/runner/aggregation.py` |
| Left out: duplicates | **397** | Of the remaining TSB-AD series, those that are exact value copies of a standalone entity. Each underlying series is counted once; the standalone copy with its official split is kept. These are all the remaining TSB-AD series, so only standalone series are ranked. A lower bound (exact matches only). | [methodology](methodology.md#counting-once), `benchmarks/dataset_overlap.json` |
| **Evaluated series** (headline) | **457** | 854 − 397 (= 1,521 − 667 − 397 in the local run). | `tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json` |
| Independent units | **349** | The 457 series after averaging UCR copies of one recording (original, `DISTORTED`, `NOISE`) into one unit: 250 UCR series are 142 independent units. Used for every mean, rank, interval and test since v0.4. | `tsad_forge/data/ucr_families.json`; `--no-variant-families` counts 457 |
| Source datasets | **9** | Groups used for the macro mean: UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA. Two groups (PSM, MBA) are a single series each. | `tsad_forge/runner/aggregation.py` |
| Metric rows | 334,604 | One row = one (run, metric). Not a count of experiments. | `MANIFEST.json` → `counts.metric_rows` |
| Learning track | **10** chapters | `docs/learn/ch01`–`ch10`, each with an English and a Korean page and one notebook. | `docs/learn/`, `notebooks/` |

## What changed from v0.3 {#from-v03}

Until December 2026 this page counted 369 duplicates, 485 series and 377 units. The duplicate search
gave up on signals that repeat one value thousands of times. Re-run on the full data after the fix, it
kept all 369 pairs and found 28 more: the 27 suspected in the
[frozen-stretch report](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/reports/frozen_stretches_20261224.md)
and one more SMAP channel. 47 of the 369 now name another standalone partner, which changes no count.

Two things changed the ranking at once, so here they are apart (dataset-macro VUS-PR, rank in brackets):

| | v0.3 runs, 485 series | v0.3 runs, 457 series | v0.4 runs, 485 series | **v0.4 runs, 457 series** |
|---|---:|---:|---:|---:|
| `sub_knn` | 0.411 (1) | 0.422 (1) | 0.447 (1) | 0.458 (1) |
| `sub_pca` | 0.363 (3) | 0.373 (6) | 0.398 (2) | 0.408 (2) |
| `ewma` | 0.374 (2) | 0.385 (2) | 0.374 (3) | 0.385 (3) |
| `knn` | 0.361 (4) | 0.384 (3) | 0.361 (4) | 0.384 (4) |
| `pca_t2spe` | 0.356 (6) | 0.380 (4) | 0.356 (5) | 0.380 (5) |
| `hotelling_t2` | 0.355 (7) | 0.377 (5) | 0.355 (6) | 0.377 (6) |
| `lof` | 0.350 (9) | 0.368 (7) | 0.351 (8) | 0.370 (7) |
| `zscore` | 0.346 (10) | 0.366 (8) | 0.346 (9) | 0.366 (8) |
| `stl_residual` | 0.351 (8) | 0.360 (9) | 0.351 (7) | 0.360 (9) |
| `ocsvm` | 0.335 (11) | 0.350 (11) | 0.338 (10) | 0.353 (10) |
| `ensemble_simple` | 0.320 (12) | 0.338 (12) | 0.333 (11) | 0.352 (11) |
| `hbos` | 0.295 (17) | 0.303 (17) | 0.324 (12) | 0.338 (12) |
| `matrix_profile` | 0.360 (5) | 0.358 (10) | 0.302 (15) | 0.295 (17) |
| `dummy` | 0.213 (21) | 0.223 (21) | 0.213 (21) | 0.223 (21) |

The v0.4 protocol moves `sub_pca` up and `matrix_profile` down (one score alignment for all), and
`hbos` up (its correction). Removing the 28 copies changes no place in the top 6 of the v0.4 runs.

## What is deliberately not a headline

- **Standalone + TSB-AD entity totals.** Adding the TSB-AD series to the standalone ones counts
  the same series twice (see the 397 above).
- **The size of the TSB-AD archive.** Most of it is excluded by the license gate, so this benchmark
  is not a TSB-AD reproduction and its numbers are not comparable with the TSB-AD paper's.
- **Anything about newer generations beating older ones.** The full runs have no Gen 3–5 rows.
- **Per-model scores without an aggregation.** A rank depends on how entities are pooled; the
  [rank-robustness table](leaderboard/full.md) lists the spread.
- **The places after the 1st.** They depend on the evaluation: the current top 3 are together in the
  top 3 in 15.7% of 3,360 settings ([rank sensitivity](rank-sensitivity.md)).

## Refreshing

When a new snapshot is published: update the snapshot name and date above, regenerate the
leaderboard (`tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json`),
re-run `scripts/check_dataset_overlap.py` if datasets changed, and regenerate the README figure
(`scripts/make_readme_figure.py`).
