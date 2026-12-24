# Which alarms are worth a visit? — `tsad-forge detect`

`tsad-forge run` scores a detector. `tsad-forge detect` answers the question that comes after:
**which stretches should someone look at, and is the telemetry in them good enough to judge the
machine?**

```bash
tsad-forge detect my_sensors.csv --train-end 2024-03-01 --out segments.json
```

No labels are needed. The span before `--train-end` (or the first `--train-ratio` of the file) is
assumed to be normal operation. The threshold is the split-conformal quantile of the scores on that
span (`--alpha`, default 1 %; see [ch08](learn/ch08_thresholding.md)).

## Why a score is not enough

An anomaly score measures how unusual a stretch is. It cannot tell a machine fault from a data
logger that keeps repeating the last reading it got while the machine was under load: both sit far
from normal, and the frozen one can easily score higher because it never moves back. Missing data
has the same problem, because gaps are interpolated before scoring.

So each segment carries evidence taken from the raw values, before interpolation:

| Column | Meaning |
|---|---|
| `start`, `end`, `start_index`, `end_index` | first and last sample of the segment (inclusive; `start`/`end` need a timestamp column) |
| `peak_score` | highest score in the segment |
| `frozen_fraction` | share of samples where most normally-moving channels repeat one value for at least `--min-run` samples |
| `missing_fraction` | share of samples where most channels have no reading |
| `triage` | `check_telemetry` if at least half of the segment is frozen or missing, otherwise `review_asset` |
| `top_channels` | up to three channels furthest from their normal mean (in training standard deviations) |

A channel counts as normally moving when at least half of its steps in the training span change the
value. Status bits and setpoints are ignored for the frozen check, since they sit still in healthy
operation too.

## Does the list depend on the training span?

The threshold and the scale of every channel come from the span you call normal. Another choice can
drop an alarm or reorder the list, so check before you act on the order:

```bash
tsad-forge detect my_sensors.csv --train-end 2024-03-01 --train-sensitivity
tsad-forge detect my_sensors.csv --train-end 2024-03-01 \
    --compare-train-end 2024-02-01 --compare-train-end 2024-02-15
```

`--train-sensitivity` repeats the run on the first and last half and the first and last three
quarters of the normal span. `--compare-train-end` (repeatable) trains from the start of the file to
that date. The test span stays the same, and no window reaches past `--train-end`, so none of them
trains on data it judges. To compare two dates, pass the later one as `--train-end`.

This is the output for the synthetic pump in the [ch09](learn/ch09_industrial.md) notebook, after
the usual segment table:

```text
Same test span, 4 other train window(s) inside the normal span:
    window  n_train  flagged_share  counted  alarms_held  alarms_not_in_list
first half      300          0.273     True            5                   3
 last half      300          0.166     True            5                   0
 first 3/4      450          0.173     True            4                   1
  last 3/4      450          0.159     True            5                   0

              start          triage  windows_held  rank rank_range
2024-01-30 11:00:00    review_asset             3     4        4-5
2024-02-11 17:00:00    review_asset             4     3        3-4
2024-02-17 00:00:00    review_asset             4     5        2-5
2024-02-22 02:00:00 check_telemetry             4     1        1-1
2024-02-24 14:00:00    review_asset             4     2        2-3
4 of 5 alarm(s) hold in all 4 counted window(s)
3 of 10 pair(s) of alarms change order in at least one window
```

| Column | Meaning |
|---|---|
| `windows_held` | counted windows in which at least half of the samples that raised this alarm are flagged again |
| `rank`, `rank_range` | place by `peak_score` in the list, and the best and worst place over all windows (`rank_min`, `rank_max` in the file output) |
| `counted` | `False` if the window flags half of the test span or more; it would confirm almost any alarm |
| `alarms_not_in_list` | alarms this window raises where the list has none |

Here the third alarm, a hot pump, ranks last. It ranks second when training stops before a hot spell
in the normal span. How urgent it is depends on whether that hot spell was normal, and only someone
who knows the machine can say.

- An alarm that holds everywhere does not hinge on the training span. It can still be harmless.
- An alarm that drops out is not false. It is the one to look at after the others.
- Several `alarms_not_in_list` in a window often mean that its data lack a condition the full span
  covers.
- With a detector that draws random numbers, such as `iforest`, part of the change is chance.

## What it does not tell you

- `triage` is a routing hint, not a diagnosis. `review_asset` does not mean the machine is faulty;
  a new recipe or operating regime also ends up there ([ch09](learn/ch09_industrial.md)).
- `check_telemetry` does not mean the machine is fine. It means this segment holds too little real
  measurement to say.
- A logger can also freeze at a normal-looking level and raise no alarm. The summary counts these
  samples as `frozen_samples_without_alarm`.
- A segment is cut where the telemetry stops being live for at least `--min-run` samples, so a fault
  right after a frozen stretch gets its own row. Shorter dropouts stay inside the segment; read the
  fractions, not only the label.
- A detector that averages over past samples, such as `ewma`, needs a few samples to calm down once
  live readings return. A short `review_asset` row right after a frozen stretch can be this echo.
- Window detectors such as `sub_pca` put a window's score at its center, the same default as
  `tsad-forge run`. An alarm can therefore start up to half a window before the event.
- If more than 20 % of the test span is flagged, the command warns that the training span probably
  does not cover the operating regime. Fix that first.
