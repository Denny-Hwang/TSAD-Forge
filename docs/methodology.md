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
  the model, decisions by the `thresholding` module (conformal by default;
  SPOT/DSPOT and quantile available, see [below](#threshold-default)). Threshold-free
  metrics (VUS-PR primary) are always reported alongside.
- **One score alignment for all windowed detectors** (`score_alignment`, default
  `center`), see [below](#score-alignment).
- **Protocol versions**: the two defaults above are bundled as `--protocol v0.4`
  (default) and `--protocol v0.3` (the settings of every published result so far),
  for both `tsad-forge run` and `benchmarks/run_all.py`.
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
  GPU name — no host identity) and `git_dirty`. A `git_dirty: true` run cannot be
  traced to an exact code state: of the 1,806 committed lite runs, 1,328 are dirty and
  478 predate the field. `run_all.py` now warns before it starts from a dirty tree.

### Score alignment {#score-alignment}

A windowed detector scores a window of `w` points; a metric needs one score per point.
Where the window's score is placed changes VUS-PR by more than the gap between most
neighbors on the leaderboard, so it is part of the protocol and not of the detector
(`tsad_forge/models/_window.py`):

| `score_alignment` | The window's score goes to | Looks ahead | Note |
|---|---|---|---|
| `center` (default) | its middle point | about `w/2` points | the padding TSB-AD uses for PCA, KNN, IForest and HBOS |
| `end` | its last point | no | use this for online deployment and when reading `mean_detection_delay` |
| `max` | every point it covers, keeping the maximum | `w − 1` points | widens every peak by `w − 1` points |
| `native` | the detector's v0.3 rule: `max` for `matrix_profile`, `end` for the rest | – | mixes rules; kept to reproduce published results |

It applies to `sub_pca`, `sub_knn`, `lof`, `ocsvm`, `iforest`, `hbos`, `knn` (only with
`window > 1`), `matrix_profile`, the window-reconstruction networks, and the members of
`ensemble_simple`. It does not apply to pointwise detectors, nor to models whose score
belongs to the window's last point by definition (forecast errors in `lstm_ad`, `lstm_p`,
`gdn`, `mtad_gat`; the last-step likelihood of `omni_anomaly`). The rule that was applied is
recorded as `score_alignment_used`.

**How much it matters.** `scripts/realign_scores.py` placed the stored scores of the published
Gen 0–2 snapshot again with one rule for every detector (485 series in 377 units, no detector
re-run; result in `benchmarks/score_alignment.json`). `matrix_profile` was stored after its maximum
was taken, so its `center` value comes from the v0.4 rerun on the same series. VUS-PR, seed mean:

| | v0.3 as published | `center` for all | `max` for all |
|---|---:|---:|---:|
| `sub_knn`, macro (rank) | 0.411 (1) | 0.447 (1) | 0.477 (1) |
| `sub_pca`, macro (rank) | 0.363 (3) | 0.398 (2) | 0.417 (2) |
| `ewma`, macro (rank) | 0.374 (2) | 0.374 (3) | 0.374 (3) |
| `matrix_profile`, macro (rank) | 0.360 (5) | 0.302 (15) | 0.360 (6) |
| `sub_knn`, UCR only | 0.211 | 0.261 | 0.358 |
| `matrix_profile`, UCR only | 0.314 | 0.271 | 0.314 |

Most of the macro order holds, but `matrix_profile` falls from 5th to 15th. Most of its published
lead on UCR came from its alignment too: 0.103 ahead of `sub_knn` in v0.3, 0.010 under `center`, and
behind it under `max`. The rerun confirms the re-placed scores: `sub_knn` and `sub_pca` reach the same
0.447 and 0.398. `max` gives the highest numbers because wide peaks fit the VUS buffer; that is a
property of the metric and not a reason to prefer it.

### Threshold default {#threshold-default}

v0.3 used the 0.99 quantile of the **test** scores. That marks 1% of the points whether or
not anything happened: 70 of 7,000 points on clean noise, every time. The default is now
split-conformal at `alpha = 0.01`, calibrated on the **train** scores.

The false-alarm target holds only while normal test points score like train points. The run
therefore records `diag_calibration_shift`, the quantile of the train scores at which the
median test score sits (0.5 = no shift), and warns above 0.9. Measured on 58 NAB and 34 SKAB
series with `zscore`, `ewma` and `sub_pca` (seed 0; false alarms counted on normal points):

| | Median false-alarm rate, target 1% | Runs with a warning |
|---|---:|---:|
| NAB: `zscore` / `ewma` / `sub_pca` | 0.9% / 1.2% / 3.6% | 5% / 10% / 17% |
| SKAB: `zscore` / `ewma` / `sub_pca` | 100% / 100% / 100% | 91% / 97% / 100% |

SKAB trains on a run with other operating conditions than its tests, so no threshold
calibrated on that train run can work there. The warning caught 108 of the 120 runs whose
false-alarm rate exceeded 10%, and fired on 9 of the other 156. It is a tripwire, not a guarantee.
VUS-PR and the other threshold-free metrics are not affected by this default.

## Profiles

| Profile | Purpose | Size | Needs |
|---|---|---|---|
| `mini` | smoke test of the whole pipeline (CI, first run on a new machine) | 5 detectors, 2 synthetic + 2 optional real entities; ~30 s | nothing (real entities run only if downloaded) |
| `lite` | CI-sized benchmark, notebooks | 21 detectors on 21 entities | public downloads |
| `open` | everything anyone can reproduce without an access application | `full` models on all openly downloadable datasets (no SWaT / WADI / Yahoo S5) | public downloads |
| `full` | complete matrix (adds access-restricted datasets when placed locally) | all detectors on all entities | GPU for Gen 3–5 |

`open` extends `full` and only narrows the dataset list, so the model matrix, normalization and
evaluation protocol are identical (`tests/test_profiles.py` enforces that no restricted dataset can enter it).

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
- **Chance-adjusted VUS-PR** (`vus_pr_adj`, column `chance-adj.`): random scores do not get
  VUS-PR 0. Their expected value is the mean of the buffered labels, so it grows with the
  anomaly ratio and the buffer width (0.86 on MBA, where `sub_knn` also gets 0.86). The
  adjusted value is `(VUS-PR − chance) / (1 − chance)`, computed per series before averaging:
  0 is random, 1 is perfect, negative is worse than random. The baseline and the formula are
  those of AutoVUS (Sylligardos et al., [arXiv:2611.30385](https://arxiv.org/abs/2611.30385)),
  applied to our fixed buffer instead of their adaptive one. VUS-PR stays the primary metric;
  the adjusted column shows how much of a mean is luck. Read its macro mean with care: where
  chance is high the scale is stretched, so the single MBA series (chance 0.86) moves it a lot.
- **UCR variants count once** ([rule 2](#counting-once)).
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
anchor windows at three positions, ≥ 99% of the overlapping samples equal) found **397 of
the 1,070 TSB-AD series to be exact copies of 338 standalone entities** (UCR 228 of 250,
SMD 22 of 28, NAB 28 of 58, SMAP 32 of 54, MSL 18 of 27, MGAB 9 of 10, PSM 1 of 1). That is every
TSB-AD series from a source with a verified license, so the primary leaderboard holds standalone
series only. An earlier version of the search missed 28 of them, because it gave up on signals that
repeat one value thousands of times. TSB-AD copies of the MIT-BIH databases (SVDB, MITDB, LTDB)
are *not* value-identical to our MBA loader. The count is a lower bound: near-copies (rescaled,
relabeled) are not detected.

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
   (CLAUDE.md §4); TSB-AD re-splits each series. The matched TSB-AD copies (397 more) are dropped from
   the primary aggregate and the charts.
2. **Macro-average over source datasets.** Entities are grouped by source dataset (a TSB-AD
   file belongs to the group of the dataset named in its file name, so a TSB-AD NAB series and
   a standalone NAB series share one group). The primary ordering is the mean VUS-PR over
   groups, each group weighing the same however many entities it has; a pooled entity mean
   would be set by whichever source has the most series (UCR 250, NAB 52, SMAP 54, ...). After
   steps 0–1 there are **457 series in 9 groups** (UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA);
   PSM and MBA are one series each, so the bootstrap intervals matter.
   *Since v0.4*, UCR copies of one recording are first averaged into one unit. 200 of the 250
   archive series are an original or its distorted/noisy copy with the same training length and
   the same labelled anomaly, which leaves 142 independent units (`tsad_forge/data/ucr_families.json`,
   built from the file names by `scripts/make_ucr_families.py`) and **349 units** overall.
   Counting all 250 separately overstates the evidence behind pooled means, normalized ranks,
   bootstrap intervals and the Friedman test. `tsad-forge viz --no-variant-families` restores the
   old counting. The grouping is a lower bound: recordings of one subject with different
   anomalies stay separate.
3. **Show how much the ranking depends on 0–2.** The rank-robustness table lists pooled,
   macro and normalized-rank positions, the range of the macro rank when each source is left
   out, a stratified bootstrap interval, and the rank after chance adjustment. In the Gen0–2
   runs the orderings differ (e.g. `lof` is 3rd pooled, 7th macro and 11th chance-adjusted;
   `matrix_profile` is 5th pooled, 17th macro and 18th chance-adjusted), so a
   bare rank without its aggregation is not reported. `sub_knn` is 1st under every aggregation
   and every leave-one-out. [Rank sensitivity](rank-sensitivity.md) combines these choices with
   alignment, buffer and label shifts and shows which conclusions survive.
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
are charged the full event length) is reported for threshold-based runs. Under `center` or
`max` alignment a window's score reaches points before the window has ended, so that delay is
not achievable online; run with `--score-alignment end` when delay matters.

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
event per series, 60 series; it says nothing about datasets with many short events. The
[rank-sensitivity study](rank-sensitivity.md) moves the labels of all 457 series.

## Known limitations

- The **lite** profile is a preview subset — a handful of entities per
  dataset, chosen for CI speed, not representativeness. Full-matrix results
  will replace it.
- PA-F1 is computed only behind `--legacy-pa`, with a warning: point
  adjustment inflates scores enough to make random scores look
  state-of-the-art (Kim et al., AAAI 2022).
- Numbers reported in prior papers under PA are **not comparable** with any
  number here.
