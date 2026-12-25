# How far does the ranking depend on evaluation choices? {#rank-sensitivity}

**At the top, only the 1st place of `sub_knn` survives every reasonable change of the evaluation.**
From 2nd place on, the order depends on how scores are aligned, how datasets are averaged and where
the labels sit. We ranked the 21 Gen 0–2 detectors again under 3,360 evaluation settings; no detector
was re-run.

Metric: VUS-PR. Data: the 457 series of the primary leaderboard (9 source datasets; 853 when TSB-AD
copies are kept). Seeds: 1, except `iforest` (3). Default setting: the
[v0.4 leaderboard](leaderboard/full.md).

![Rank range of each detector over 3,360 evaluation settings](assets/rank_sensitivity_ranges.svg)

With the right setting, 11 of the 21 detectors reach the top 3. In a narrow grid of 576 settings,
without the choices most open to dispute, 8 still do.

## Which conclusions hold

Share of settings in which the conclusion is true:

| Conclusion | All 3,360 | Narrow 576 | Verdict |
|---|---:|---:|---|
| `sub_knn` beats `matrix_profile` | 100% | 100% | holds |
| `hbos` beats `iforest` | 100% | 100% | holds |
| `sub_knn` is 1st | 99.9% | 100% | holds |
| every detector beats random scores (`dummy`) | 98.8% | 100% | holds |
| `iforest` is outside the top 10 | 97.5% | 99.8% | holds |
| the last four are `online_cusum`, `online_ewma`, `spectral_residual`, `dummy` | 73.0% | 91.0% | mostly holds |
| `sub_pca` beats `ewma` | 67.6% | 82.6% | depends |
| `sub_pca` is in the top 3 | 52.0% | 55.6% | depends |
| `ewma` beats `matrix_profile` | 51.7% | 44.8% | reverses |
| `ewma` beats `lof` | 46.1% | 28.2% | reverses |
| `matrix_profile` is outside the top 10 | 37.9% | 34.5% | reverses |
| `ewma` is in the top 3 | 33.6% | 19.3% | reverses |
| the top 3 are `sub_knn`, `sub_pca`, `ewma` | 15.7% | 9.4% | reverses |

A clear statistical difference is not the same as a conclusion that holds. In the default setting a
bootstrap over series separates 177 of the 210 detector pairs. Of these, 66 keep their order in fewer
than 95% of all settings, and 56 in fewer than 95% of the narrow grid.

## Which choice matters most

![Share of detector pairs that change order when one choice changes](assets/rank_sensitivity_choices.svg)

Aggregation, label shift, TSB-AD copies and score alignment each reverse more than twice as many pairs
as drawing the series again within each source (2.7%). Drawing the nine source datasets again reverses
10.4%, so having only nine sources is as large an uncertainty. When all choices vary together, 15.7% of
the pairs differ from the default order on average (Kendall τ 0.69).

## One choice at a time

Default: `center` alignment, automatic buffer per series, no chance correction, macro mean over
sources, UCR variants merged, TSB-AD copies dropped, true labels.

| Changed choice | Top 3 | Pairs reversed (of 210) | Largest move |
|---|---|---:|---|
| none (default) | sub_knn, sub_pca, ewma | – | – |
| alignment: end | sub_knn, ewma, knn | 5 | sub_pca 2 → 6 |
| alignment: max | sub_knn, sub_pca, lof | 14 | matrix_profile 17 → 12 |
| buffer: none | sub_knn, sub_pca, knn | 16 | ensemble_simple 11 → 7 |
| buffer: half the automatic width | sub_knn, sub_pca, knn | 7 | cusum 14 → 16 |
| buffer: twice the automatic width | sub_knn, sub_pca, ewma | 1 | cusum 14 → 13 |
| buffer: fixed 100 | sub_knn, sub_pca, knn | 9 | cusum 14 → 16 |
| chance correction | sub_knn, sub_pca, knn | 20 | ensemble_simple 11 → 4 |
| macro mean without PSM and MBA (one series each) | sub_knn, ewma, sub_pca | 9 | cusum 14 → 12 |
| pooled mean | sub_knn, sub_pca, lof | 28 | matrix_profile 17 → 5 |
| mean rank | sub_knn, lof, sub_pca | 41 | matrix_profile 17 → 6 |
| UCR variants counted separately | sub_knn, sub_pca, ewma | 0 | – |
| TSB-AD copies kept | sub_knn, sub_pca, stl_residual | 17 | stl_residual 9 → 3 |
| labels moved by ±25 (3 draws) | sub_knn, sub_pca, ewma | 3 | cusum 14 → 13 |
| labels moved by ±100 (3 draws) | only the 1st is the same | 21–28 | cusum 14 → 2 in one draw |

Two sources explain much of this.

- **UCR and `matrix_profile`.** `matrix_profile` is strong only on UCR and MGAB. UCR weighs little in
  the macro mean (17th) and a lot in the pooled mean (5th). Even on UCR it beats `sub_knn` only under
  `center` alignment: 0.276 against 0.266, but 0.183 against 0.215 under `end` and 0.321 against 0.365
  under `max`.
- **SKAB and `ewma`.** Without SKAB, `ewma` falls from 3rd to 8th and `lof` from 7th to 11th
  (Kendall τ 0.76). Leaving out any other source keeps τ at 0.91 or higher.

## How to read the leaderboard

1. Quote a rank with its range: `ewma` is 3rd, with a 90% range of 2 to 11.
2. "`sub_knn` is 1st; the order after it depends on the evaluation" is supported. "`matrix_profile` is
   one of the weakest detectors" is not.
3. Show macro, pooled and mean-rank order side by side, because aggregation matters most.

## Method

`scripts/score_multiverse.py` scores the stored raw scores again under every setting, and
`scripts/rank_sensitivity.py` ranks the detectors and draws the figures.

| Choice | Levels | Narrow grid |
|---|---|---|
| score alignment | end, center, max | all |
| largest VUS buffer | 0, half, automatic, double, fixed 100 | without 0 |
| chance correction | none, (score − chance) / (1 − chance) | both |
| aggregation | macro, macro without PSM and MBA, pooled, mean rank | without the second |
| UCR variants | merged, separate | both |
| TSB-AD copies | dropped, kept | dropped only |
| labels | true; every event moved by ±25 or ±100 samples, 3 draws each | without ±100 |

- **Weights.** Each level of a choice counts the same; the three draws of a label shift share one level.
- **Reversal rate.** The share of detector pairs that change order when only one choice changes,
  averaged over all settings of the other choices.
- **Left out.** One TSB-AD copy of SMD (`076_SMD_id_20`) is dropped for all detectors because `sub_pca`
  had failed on it when this study was made. It matters only where copies are kept.
- **Resampling.** 2,000 bootstrap draws for the pairs, 1,000 for the reversal rates.
- **Checks.** All 19,640 stored VUS-PR values were computed again; the largest difference was below
  1e-15. The fast VUS equals the library's on a sample of series and in the tests.

```bash
python scripts/score_multiverse.py --results-dir benchmarks/results_full_v04 --out benchmarks/results_multiverse
python scripts/rank_sensitivity.py --scores benchmarks/results_multiverse \
    --specs benchmarks/rank_sensitivity_specs.parquet --figures docs/assets
```

`benchmarks/rank_sensitivity.json` holds every number on this page, including all 210 pairs, and
`benchmarks/rank_sensitivity_specs.parquet` the ranks in each of the 3,360 settings. The v0.4 raw scores
are not published yet. The published v0.3 scores can be scored the same way, except for two alignments of
`matrix_profile`, which was stored after its maximum was taken.

## Tie rule of `ensemble_simple` {#ensemble-ties}

This study found that `ensemble_simple` gave different scores on different computers. It ranks the
scores of its four members, and tied scores were ordered by `numpy.argsort`, whose default sort is not
stable. Rebuilding the stored scores on Linux changed VUS-PR by more than 0.001 on 30 of the 457 series,
by up to 0.41 on one SMAP channel.

Model version 2 gives tied scores their average rank. With the same member scores, macro VUS-PR moves
from 0.352 to 0.353 and the rank stays 11th; 36 of the 457 series change by more than 0.001, by up to
0.29. The published leaderboard and this page still use version 1.

## Limits

- **Shares are not probabilities.** They depend on the settings we chose and their weights, which is why
  the narrow grid is shown as well. The list of settings is ours, not yet derived from a survey of
  published practice.
- **Classical detectors only.** There are no v0.4 results for Gen 3–5.
- **Mean alignment is missing.** Averaging all windows that cover a point is common in earlier
  benchmarks. On the published v0.3 scores it gives macro VUS-PR 0.472 for `sub_knn` and 0.427 for
  `sub_pca`; `matrix_profile` is not measured.
- **The label shift is an assumption.** ±100 samples may be too much for series with short events. We
  did not measure real label errors.
- **Two sources have one series.** PSM and MBA do not vary in the bootstrap, so 177 clear pairs is
  probably too many.
- **Default hyperparameters.** The effect of tuning on the ranking is not measured.

## Related work

We found no study that combines the choices specific to time series (alignment, buffer, label shift,
copies) and tests ranking conclusions against them. This was a search, not a systematic review.

| Work | What it does | What is left open |
|---|---|---|
| [Why Ranking Anomaly Detection Algorithms Isn't as Reliable](https://arxiv.org/abs/2608.04613) | how datasets, metrics, hyperparameters and seeds move rankings | choices specific to time series |
| [MIRTO](https://arxiv.org/abs/2610.02136) | reversal rates over 15,552 evaluation settings in brain MRI | the same frame for time series |
| [Disjoint or Overlapping?](https://arxiv.org/abs/2606.09874) | window overlap changes the ranking of reconstruction models | end, center and max alignment with VUS-PR |
| [AutoVUS](https://arxiv.org/abs/2611.30385) | the buffer raises chance scores; a correction | what the correction does to conclusions |
| [VUS (VLDB Journal 2025)](https://www.paparrizos.org/papers/BoniolVLDBJ25.pdf) | robustness of the metric to lag | robustness of ranking conclusions |
| [Multiple Comparison Matrix](https://arxiv.org/abs/2305.11921) | mean ranks change with the set of methods compared | the effect of sources and aggregation |
