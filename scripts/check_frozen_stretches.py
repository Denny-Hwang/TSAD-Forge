#!/usr/bin/env python3
"""Audit frozen (repeated-value) stretches in the TSAD-Forge benchmark data. Read-only.

Usage (needs the datasets under data/, see `tsad-forge download`):

    python scripts/check_frozen_stretches.py --data-dir data --out frozen_audit_out [--datasets ucr,smap,msl]

It only reads data/ and writes series.csv and events.csv into --out (keep them out of git).

A channel is "moving" when, in the training span, at least half of its steps change the value and
at most half of its runs repeat. On a moving channel a run of L equal samples is reported when
  * L >= 6, and
  * fewer than ALPHA such runs are expected by chance, given how often that channel repeats a value
    in training (this is what protects coarsely quantised sensors), and
  * L is longer than any run in the training span.
Status bits, setpoints and on/off channels are listed as not applicable, never as frozen.
A repeated value is an observation, not a diagnosis: idle machines and injected flat anomalies look
the same as a stopped logger.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FLOOR, ALPHA = 6, 0.01
DATASETS = [
    "ucr",
    "smap",
    "msl",
    "nab",
    "skab",
    "smd",
    "psm",
    "mba",
    "mgab",
    "tsb_ad_u",
    "tsb_ad_m",
]
SINGLE = {"psm", "mba"}


def runs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and length of maximal runs of one repeated value; NaN never repeats."""
    starts = np.flatnonzero(np.r_[True, ~(x[1:] == x[:-1])])
    return starts, np.diff(np.r_[starts, len(x)])


def profile(x: np.ndarray) -> dict:
    _, length = runs(x)
    return {
        "move": (len(length) - 1) / max(len(x) - 1, 1),
        "repeat": float(
            (length >= 2).mean()
        ),  # chance that a run goes on; robust to one long freeze
        "n_runs": len(length),
        "longest": int(length.max()),
    }


def chance_length(repeat: float, n_runs_train: int, n_runs_test: int) -> int:
    p = min(max(repeat, 1 / n_runs_train), 1 - 1e-12)
    return max(FLOOR, math.ceil(1 + math.log(ALPHA / n_runs_test) / math.log(p)))


def raw_split(name: str, params: dict, data_dir: Path):
    from tsad_forge.data.registry import load_dataset

    ds = load_dataset(name, data_dir=data_dir, **params)
    train = ds.train.reshape(len(ds.train), -1)
    test = ds.test.reshape(len(ds.test), -1)
    if name == "psm":  # the loader interpolates gaps; go back to the file so NaN stays NaN
        frames = [pd.read_csv(data_dir / "psm" / f"{p}.csv") for p in ("train", "test")]
        train, test = (
            f.drop(columns=[c for c in f if "timestamp" in c.lower()]).to_numpy(float)
            for f in frames
        )
    return train, test, np.asarray(ds.labels).astype(int)


def audit(name: str, channel: str, train, test, labels) -> tuple[dict, list[dict]]:
    events, moving, longest_in, longest_out = [], 0, 0, 0
    train_frozen = 0
    covered = np.zeros(len(test), bool)
    cum = np.r_[0, np.cumsum(labels)]
    for j in range(test.shape[1]):
        a, b = profile(train[:, j]), profile(test[:, j])
        if a["move"] < 0.5 or a["repeat"] > 0.5:
            continue
        moving += 1
        need = chance_length(a["repeat"], a["n_runs"], b["n_runs"])
        train_frozen += a["longest"] >= chance_length(a["repeat"], a["n_runs"], a["n_runs"])
        start, length = runs(test[:, j])
        in_label = cum[start + length] - cum[start]
        longest_in = max(longest_in, int(length[in_label > 0].max(initial=0)))
        longest_out = max(longest_out, int(length[in_label == 0].max(initial=0)))
        for i in np.flatnonzero((length >= need) & (length > a["longest"])):
            covered[start[i] : start[i] + length[i]] = True
            events.append(
                {
                    "dataset": name,
                    "channel": channel,
                    "column": j,
                    "test_start": int(start[i]),
                    "length": int(length[i]),
                    "needed": need,
                    "longest_in_train": a["longest"],
                    "labelled_share": round(float(in_label[i] / length[i]), 3),
                }
            )
    return {
        "dataset": name,
        "channel": channel,
        "n_train": len(train),
        "n_test": len(test),
        "label_rate": round(float(labels.mean()), 5),
        "n_columns": test.shape[1],
        "moving_columns": moving,
        "columns_frozen_in_train": int(train_frozen),
        "frozen_samples": int(covered.sum()),
        "frozen_samples_labelled": int((covered & (labels == 1)).sum()),
        "longest_run_touching_label": longest_in,
        "longest_run_outside_label": longest_out,
    }, events


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("frozen_audit_out"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()
    from tsad_forge.data.entities import list_entities

    series, events, missing = [], [], []
    for name in args.datasets.split(","):
        params_list = [{}] if name in SINGLE else list_entities(name, args.data_dir)
        if not params_list:
            missing.append(name)
        for params in params_list:
            channel = str(next(iter(params.values()), "all")).replace("/", "_")
            try:
                train, test, labels = raw_split(name, params, args.data_dir)
            except FileNotFoundError:
                missing.append(f"{name}/{channel}")
                continue
            except Exception as exc:  # keep going, but say so
                missing.append(f"{name}/{channel}: {type(exc).__name__}: {exc}")
                continue
            row, ev = audit(name, channel, train, test, labels)
            series.append(row)
            events += ev
        print(f"{name}: {sum(r['dataset'] == name for r in series)} series", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(series).to_csv(args.out / "series.csv", index=False)
    pd.DataFrame(events).to_csv(args.out / "events.csv", index=False)
    print(f"wrote {len(series)} series and {len(events)} frozen stretches to {args.out}")
    if missing:
        print("not checked:", *missing, sep="\n  ", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
