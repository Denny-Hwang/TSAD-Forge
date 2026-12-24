# Frozen stretches in the benchmark data

- Date: 2026-12-24
- Scope: the 485 evaluated series of snapshot `results-full-cpu-20261124` (21 detectors, Gen 0–2, v0.3 scoring)
- Tables: [`benchmarks/frozen_stretches.json`](../benchmarks/frozen_stretches.json)
- Status: labels, scores and the leaderboard are unchanged

## Findings

1. **Frozen values barely move the ranking.** Leaving out the 12 series whose labelled anomaly is itself a freeze changes no rank. Dropping normal-labelled freezes from scoring in SMD `machine-3-10` and eight NAB tweet series swaps ranks 15 and 16 (`poly`, `iforest`).
2. **Single series do change.** On `machine-3-10` the median detector goes from 0.26 to 0.49 VUS-PR once the frozen, normal-labelled samples are left out.
3. **27 of the 485 series look like duplicates.** The overlap check skipped signals that repeat one value often. Without them the macro rank of `matrix_profile` goes from 4 to 10; `sub_knn` and `ewma` stay first and second.

A repeated value is an observation. Whether a logger stopped, a machine was idle or the flat stretch was injected cannot be read from the values alone.

## What was checked

| How | Series | Sources | Not visible |
|---|---:|---|---|
| Raw values, training span included | 126 | NAB 52, SKAB 34, SMD 28, MGAB 10, PSM, MBA | – |
| Test values recovered from published scores | 264 | UCR 250, TSB-AD-U 14 | training span |
| All columns together, from published scores | 95 | SMAP 54, MSL 27, TSB-AD-M 14 | training span; a freeze of single columns |

For a univariate series the stored `zscore` and `ewma` scores determine the test values up to scale and sign. On the 68 series where raw values were available as well, all 1,633 runs of six or more equal samples came out with the same position and length.

A run counts as *rare* when it is on a column that normally moves, is unlikely by chance given how often that column repeats a value, and (where training data was available) is longer than any run in training. 408 series have a column that normally moves; 126 of them contain a rare run. A fixed length does not work across datasets: a 6-sample rule marks 3,092 samples of NAB `Twitter_volume_PFE`, the chance-corrected rule 809, and only 32 are in a run longer than any in training.

## Cases that matter

| Series | Observation |
|---|---|
| SMD `machine-3-10` | Column 34 is 0 for the last 9,033 minutes, column 35 almost entirely. The label at the onset covers 18 minutes. |
| NAB `realTweets` (10 files) | All read 0 from 2015-03-11 07:02 to 09:07. Only AMZN is labelled there. Effect on VUS-PR: at most 0.003. |
| UCR 153, 158, 169, 171, 172, 248 | The label contains the longest run of the test span, at least 3x any other. |
| UCR 189 | A 92-sample flat run starts 4 samples after a 2-sample label. |
| SMAP A-4, G-1, P-1, S-1 | All columns stop for 73–152 samples inside the label. |
| NAB `art_daily_flatmiddle` | 276 samples at 40.0, flat by design. |

On 7 of the 12 series whose anomaly is a freeze, scoring each sample by the length of its run beats all 20 detectors. Wu & Keogh (TKDE 2021, arXiv:2009.13807) already noted that some NASA anomalies are a signal turning constant and showed the inconsistent labels of G-1.

## Duplicates the overlap check missed

`_find` returned "no match" when more than 3,000 positions could start a match, which is normal for on/off, counted and coarsely rounded signals. Six series with raw values at hand (NAB 2, SMD 4) did not even match themselves; without the limit they match exactly.

| Evidence | Series |
|---|---:|
| Values equal (NAB 2, SMD 4, UCR 3; UCR compared after recovering both sides from scores) | 9 |
| Same length, labels and change points (SMAP) | 15 |
| Likely, not confirmed: SMAP_id_27 / A-1, MSL_id_5 / P-10, PSM_id_1 / PSM | 3 |

The old check also accepted a multivariate copy on a single equal column. In 10 of its 52 multivariate pairs that named the wrong partner (for example eight MSL files paired with C-2 through a command column). All ten have a better partner, so the count of 369 is not affected, but the "279 standalone entities" in the methodology page may be.

### To settle on a machine with all datasets

```bash
python scripts/check_dataset_overlap.py --out /tmp/dataset_overlap.json
```

1. Do the 24 series with strong evidence appear under `pairs`, and what happens to the three likely ones?
2. Are all 369 current pairs still there? A pair that disappears needs a look before anything is replaced.
3. Does `unresolved` (equal values, but an almost constant signal without agreeing labels) hold anything from a licence-verified source?

Then replace `benchmarks/dataset_overlap.json`, rebuild the leaderboard and update the 369, 485 and 279 in the docs. Detector scores do not have to be recomputed. The ranks above use one unit per series; grouping UCR variants would change them again.

The new check was run on real data for the parts available here: it found the six raw-value cases and a whole SMD machine, and comparing each of the 1,064 SMD columns with the other 27 machines confirmed no copy (6 stayed unresolved).

## Limits

- Training spans of UCR, SMAP, MSL and TSB-AD were not seen. `scripts/check_frozen_stretches.py` covers them where the data is present.
- For SMAP and MSL a freeze of one column while others move is invisible here.
- One snapshot, Gen 0–2 only, one seed except `iforest` (3).
- No licence-gated run was used. Univariate score files allow the test values to be recovered up to scale and sign, so scores of data that must not be redistributed should stay unpublished.
