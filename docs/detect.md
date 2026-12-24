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
- If more than 20 % of the test span is flagged, the command warns that the training span probably
  does not cover the operating regime. Fix that first.
