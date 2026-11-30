# Benchmark methodology

This page states exactly how every number on the leaderboard is produced —
including the policies that could bias results if left implicit.

## Protocol

- **Split**: each dataset's official train/test split; train is assumed
  normal-dominated (unsupervised setting). No test statistics leak into
  preprocessing — z-score normalization uses train mean/std only.
- **Seeds**: deterministic models run once; stochastic (deep) models run 3 seeds
  and all runs are stored individually (seed averages are computed at
  aggregation time, never before).
- **Thresholding** is separated from models: continuous scores are produced by
  the model, decisions by the `thresholding` module (quantile by default;
  SPOT/DSPOT and conformal available). Threshold-free metrics (VUS-PR primary)
  are always reported alongside.
- **Raw scores are stored** (`benchmarks/results/scores/*.npz`) so every metric
  can be recomputed without re-running models.
- **Normalization options** (`normalize_params`): `std_floor` lower-bounds the
  train standard deviation and `clip` truncates z-scores. Channels that are
  *nearly* constant in train (e.g. SMD machine-1-1 channel 33, std 1.5e-5) reach
  |z| ≈ 7×10⁴ in test and make squared reconstruction errors explode to ~10⁸;
  `std_floor: 0.01` is a safe floor for min-max-scaled data. The default (empty)
  keeps the legacy behavior so existing results stay comparable. Every run
  records `diag_test_input_absmax` so the problem is visible after the fact.
- **Score health**: NaN/inf anomaly scores fail the run instead of being
  coerced into a metric — a numerically collapsed model must not get a score.
- **VUS buffer width** (`sliding_window`): legacy fixed `100`, or `"auto"` for a
  per-series period estimated from the autocorrelation (the TSB-AD convention;
  own implementation, numerical parity with TSB-AD's helper is not tested).
  The width actually used is recorded as `diag_vus_window`.
- **Execution device** (`device: auto | cpu | cuda | cuda:N | mps`): resolved before
  hashing and part of the experiment identity for torch models — CPU and GPU
  runs of the same config are different experiments (GPU kernels and
  mixed precision are not bit-identical to CPU). `mps` (Apple Silicon) is used
  only when requested explicitly; `auto` never picks it. In aggregation, MPS runs
  are reported as a separate model, `<model>@mps`, so they never replace a
  CPU/CUDA row of the same model, entity and seed. CPU and CUDA runs share the
  model name, so a newer CUDA run still supersedes an older CPU run. Each run
  JSON also records an environment fingerprint (Python/library versions, CUDA,
  GPU name — no host identity) and `git_dirty`.

## Profiles

| Profile | Purpose | Size | Needs |
|---|---|---|---|
| `mini` | smoke test of the whole pipeline (CI, first run on a new machine) | 5 detectors, 2 synthetic + 2 optional real entities; ~30 s | nothing (real entities run only if downloaded) |
| `lite` | CI-sized benchmark, notebooks | 21 detectors on 21 entities | public downloads |
| `open` | everything anyone can reproduce without an access application | `full` models on all openly downloadable datasets (no SWaT / WADI / Yahoo S5) | public downloads |
| `full` | complete matrix (adds access-restricted datasets when placed locally) | all detectors on all entities | GPU for Gen 3–5 |

`open` extends `full` and only narrows the dataset list, so the model matrix, normalization and
thresholds are identical (`tests/test_profiles.py` enforces that no restricted dataset can enter it).

## Hyperparameter policy

**All models run with paper/library defaults. No per-dataset tuning is
performed, for any model.** This is a deliberate fairness choice: tuning
budget is a hidden variable that has flipped rankings in prior TSAD
comparisons (see TSB-AD's HP-sensitivity discussion). It also means every
number here is a *default-configuration* result — a tuned deployment may do
better, and models whose defaults were set on similar data have an inherent
advantage. The optional tuned track below addresses this without touching the
default results.

**Tuned track (optional).** `benchmarks/hpo.py` runs an equal-budget, seeded
random search for every model (`configs/hpo/*.yaml`; default config is always
trial 0). Selection uses only **tuning entities that are disjoint from the
evaluation profile**: the study refuses to run if they overlap, following
TSB-AD's tuning/evaluation split, so no hyperparameter is ever chosen with an
evaluation entity's labels. Selected parameters are written with their
provenance to `configs/hpo/selected/`. A profile that references them
(`tuned_params:`, e.g. `configs/lite_tuned.yaml`) reports `<model>@tuned`
**next to** the default row, which makes the tuning gain visible instead of
silently replacing defaults. Search spaces (`configs/hpo/spaces.yaml`) are kept
deliberately narrow, because the width of a space is itself hidden budget.

**Training budget (DL).** `configs/lite_dl.yaml` is a CPU smoke profile
(3–5 epochs, window 32) — its DL numbers understate what these models can do
and must not be read as a generation verdict. `configs/lite_dl_gpu.yaml` gives
every Gen3–5 model the same budget: up to 50 epochs with **early stopping on a
temporal validation split** (the last 20% of *train* — test labels are never
used), learning-rate reduction on plateau, and bf16 autocast on CUDA. It uses
the same entity list as `configs/lite.yaml`, so DL and Gen1–2 results are
comparable entity by entity. The number of epochs actually run is recorded per
run (`diag_epochs_run`).

## Measurement

- `runtime_fit_s` / `runtime_score_s`: wall-clock around `fit()` and `score()`
  only, with **no profiler active** inside the timed sections.
  `runtime_s = fit + score`. Threshold calibration is excluded.
- `peak_mem_mb`: peak process-RSS increment over the section baseline, sampled
  by a background thread every 20 ms. Sub-interval spikes can be missed —
  an accepted trade-off for unbiased runtimes.
- `peak_vram_mb`: recorded (in the run's JSON summary) only when the model
  actually ran on CUDA, from `torch.cuda.max_memory_allocated`. CPU-only runs
  have no VRAM number — earlier versions mislabeled host memory under this
  name; that column is gone.

## Aggregation rules

- The unit of aggregation is the **entity** (a dataset channel/machine/series).
  Leaderboard means are entity means of seed means.
- Every mean is shown with an **entity-bootstrap 95% CI** and the number of
  entities it covers. A mean over few entities with a wide CI is weak evidence.
- A **Friedman test** over the complete-coverage entity set gates the ranking
  claim: if it does not reject, adjacent ranks must be read as ties. The
  critical-difference diagram shows which pairs are separable.
- **Coverage-aware comparison**: models are not all run on the same entities
  (the DL profile covers far fewer). The leaderboard therefore sorts by
  **normalized rank** — each entity's rank rescaled to [0, 1] so entities with
  different numbers of competitors are comparable — and adds a
  **shared-entity** mean over only the entities *every* model ran on. The
  generation chart likewise draws only entities covered by every generation,
  one point per (model, entity).
- Data variants without a channel key (e.g. `synthetic` with different
  `n_dims`) are separate entities, suffixed with their data hash.
- Results are deduplicated by experiment identity
  (model, dataset, channel, seed, data-hash): when a default-config change
  causes a re-run, only the latest result counts — stale runs can never be
  double-counted.
- Missing data (restricted datasets, blocked mirrors) is reported as `no_data`,
  never silently dropped.

### Counting each series once, from licensed sources only (full profile) {#counting-once}

TSB-AD-U/M are curated from public datasets that the full profile also evaluates as
standalone datasets with their official train/test splits. A value-level comparison
(`scripts/check_dataset_overlap.py`, result in `benchmarks/dataset_overlap.json`; 32-sample
anchor windows at three positions, ≥ 99% of the overlapping samples equal) found **369 of
the 1,070 TSB-AD series to be exact copies of 279 standalone entities** (UCR 191 of 250,
SMD 22 of 28, NAB 26 of 58, SMAP 19 of 54, MSL 12 of 27, MGAB 9 of 10). TSB-AD copies of
the MIT-BIH databases (SVDB, MITDB, LTDB) and PSM are *not* value-identical to our MBA/PSM
loaders. The count is a lower bound: near-copies (rescaled, relabeled) are not detected.

Rules for the primary leaderboard, chosen so that no series is weighted twice, no protocol is
silently replaced, and no data of unclear terms is used:

0. **License gate.** The TSB-AD repository's Apache-2.0 license does not cover the datasets it
   curates; its sources have different (sometimes access-restricted) terms, and it ships Yahoo S5 and
   SWaT samples that are restricted as standalone datasets. A TSB-AD series enters the
   leaderboards only if its source dataset has a license documented in this repository (the
   standalone loaders' cards: UCR, SMD, NAB, SMAP, MSL, MGAB, PSM). Every other source (Yahoo, WSD,
   Exathlon, SVDB, OPPORTUNITY, GHL, MITDB, Stock, IOPS, TAO, TODS, LTDB, NEK, CATSv2, SWaT, ...) is
   excluded until its license is verified and added to `LICENSE_VERIFIED_TSB_SOURCES`
   (`tsad_forge/runner/aggregation.py`): **667 of the 1,521 entities with a defined VUS-PR**.
1. **Keep the standalone copy.** It follows the dataset's official train/test split
   (CLAUDE.md §4); TSB-AD re-splits each series. The matched TSB-AD copies (369 more) are dropped from
   the primary aggregate and the charts.
2. **Macro-average over source datasets.** Entities are grouped by source dataset (a TSB-AD
   file belongs to the group of the dataset named in its file name, so a TSB-AD NAB series and
   a standalone NAB series share one group). The primary ordering is the mean VUS-PR over
   groups, each group weighing the same however many entities it has; a pooled entity mean
   would be set by whichever source has the most series (UCR 250, NAB 52, SMAP 54, ...). After
   steps 0–1 there are **485 entities in 9 groups** (UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA);
   PSM and MBA are one series each, so the bootstrap intervals matter.
3. **Show how much the ranking depends on 0–2.** The rank-robustness table lists pooled,
   macro and normalized-rank positions, the range of the macro rank when each source is left
   out, and a stratified bootstrap interval. In the Gen0–2 snapshot the pooled and macro
   orderings differ (e.g. `ewma` is 6th pooled and 2nd macro; `stl_residual` 3rd pooled and
   8th macro), so a bare rank without its aggregation is not reported. `sub_knn` is 1st under
   every aggregation and every leave-one-out.
4. **TSB-AD stays a separate track, as a license-verified subset.** The TSB-AD-U/M series of
   verified sources (no deduplication) are reported per variant. This is a small subset of the
   archive, so it is **not** comparable with the TSB-AD paper's numbers.

Never add entity counts across a standalone dataset and TSB-AD.

## Online track (experimental)

`online_*` models are **prequential**: each point is scored using only the
past, then the state is updated — unlike batch models, which score the test
set after seeing all of it. The two families appear in the same tables, but
this asymmetry favors batch models; read online rows as a harder setting.
`mean_detection_delay` (steps from event start to first alarm; missed events
are charged the full event length) is reported for threshold-based runs.

## Label sensitivity {#label-sensitivity}

Event boundaries in anomaly labels are a judgment call (Wu & Keogh, TKDE 2021). To see how much
a ranking depends on them, `scripts/label_sensitivity.py` re-scores the stored raw scores after
moving every labeled event by ±25 or ±100 samples (random sign per event, event length kept) and
compares the model ranking with the unshifted one. Setup: 60 UCR series (every fourth of 250,
one event each), 21 Gen 0–2 detectors, seed 0; result in `benchmarks/label_sensitivity.json`.

| Shift | Spearman ρ vs unshifted ranking, VUS-PR | Spearman ρ, AUC-PR |
|---:|---:|---:|
| ±25 samples | 0.948 | 0.841 |
| ±100 samples | 0.876 | 0.776 |

The tolerance built into VUS keeps the ranking more stable than a plain AUC-PR does, but a
±100-sample shift still reorders mid-table detectors, while the top two on this subset
(`matrix_profile`, `sub_knn`) keep their places. Absolute scores fall a lot (e.g. `matrix_profile`
0.329 → 0.166 at ±100), so compare scores only under the same labels. Limits: UCR only, one
event per series, 60 series; it says nothing about datasets with many short events.

## Known limitations

- The **lite** profile is a preview subset — a handful of entities per
  dataset, chosen for CI speed, not representativeness. Full-matrix results
  will replace it.
- PA-F1 is computed only behind `--legacy-pa`, with a warning: point
  adjustment inflates scores enough to make random scores look
  state-of-the-art (Kim et al., AAAI 2022).
- Numbers reported in prior papers under PA are **not comparable** with any
  number here.
