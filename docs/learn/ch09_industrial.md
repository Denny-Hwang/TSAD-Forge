# ch09 — Industrial Practice: a Semiconductor FDC/ATE Perspective

> Companion notebook: `notebooks/ch09_industrial.ipynb` — the BYOD workflow

## The gap between benchmarks and the fab

| Benchmark assumption | Semiconductor FDC/ATE reality |
|---|---|
| a normal train span exists | "normal" changes with every recipe and PM cycle |
| uniform sampling | per-step sampling rates differ; event-driven logging |
| one long continuous series | many short fragments per wafer/lot |
| point labels | weak labels at the level of "this lot failed" |

## Regime vs fault — the most common failure mode

Recipe switches, post-PM behavior and seasonal shifts are **operating-regime changes**:
statistically anomalous, but not faults. Mitigations:

1. split data by regime metadata (recipe ID, …) and train per-regime models
2. drift-adaptive thresholds like DSPOT (ch08)
3. separate changepoint detection from anomaly detection — SKAB labels both

## A high score is not always an equipment fault

A data logger that keeps repeating one reading looks at least as unusual as a real fault, and it can
score higher. In the notebook's synthetic pump the frozen logger gets the highest score (48) and the
real fault a lower one (36). Going by the score alone would send the crew to a healthy pump.

- Check the raw readings first. [`tsad-forge detect`](../detect.md) marks alarms made of repeated or
  missing readings as `check_telemetry`.
- Check whether the order survives another choice of normal data (`--train-sensitivity`). In the
  notebook the hot-pump alarm moves from last place to second when training leaves out one hot spell.

## Sparse labels, irregular sampling, cold start

- **Sparse labels**: select models with threshold-free metrics (VUS), then set the
  threshold with conformal calibration on normal data *from the same operating condition*
- **Irregular sampling**: breaks the SSM Δ-discretization assumption (ch06) —
  resample, or add the interval as a feature. Matrix Profile also assumes uniform
  sampling.
- **Cold start**: no train data for a new tool or recipe — foundation-model zero-shot
  (ch06) or transfer from similar equipment. The SECOM card (docs/datasets/secom.md)
  illustrates the difference between a time-series problem and static FDC summary
  statistics.

## The BYOD workflow

```bash
# unlabeled CSV: scores + threshold decisions only
tsad-forge run --model sub_pca --data my_sensor.csv

# with a label column, the full metric suite is computed
tsad-forge run --model iforest --data my_labeled.csv --seed 0

# another target false-alarm rate, or an EVT threshold
tsad-forge run --model sub_pca --data my_sensor.csv --threshold-alpha 0.001
tsad-forge run --model sub_pca --data my_sensor.csv --threshold spot

# online use: do not let a score depend on future points
tsad-forge run --model sub_pca --data my_sensor.csv --score-alignment end
```

CSV conventions: numeric columns = channels, optional `timestamp` column = ordering,
optional `label` column = 0/1. Missing values are linearly interpolated. The span
before the first anomaly becomes train (preserving the unsupervised assumption).

**Recommended starting combo**: `sub_pca` + `conformal` (the default threshold) — simple and
fast. Its false-alarm target holds only while the machine runs as it did in the training
span; with a 1% target the measured median was 3.6% on NAB and 100% on SKAB, where the
operating condition changes ([ch08](ch08_thresholding.md)). If the run prints a
`calibration-shift` warning, split by regime or recalibrate before you trust an alarm. Only
then consider deep models (the leaderboard is the evidence for this ordering).
