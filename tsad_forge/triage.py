"""`tsad-forge detect`: turn anomaly scores into a short list of segments to look at.

A score says *how unusual* a stretch is, not *whose problem* it is. A data logger that repeats its
last reading while the machine was under load looks just as unusual as a machine fault, so every
alarm segment also carries evidence about the telemetry itself:

* **frozen** -- most channels that normally move repeat the same value for ``min_run`` samples;
* **missing** -- most channels have no reading (these samples are interpolated before scoring).

``triage`` is a routing hint computed from those two fractions, not a diagnosis:
``check_telemetry`` means the segment holds too little real measurement to judge the asset,
``review_asset`` means the readings are live and someone should look at the machine.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from tsad_forge.data.loaders.file import interpolate_missing, read_frame
from tsad_forge.data.schema import label_events
from tsad_forge.evaluation.protocol import check_scores, set_seed, zscore_normalize
from tsad_forge.evaluation.thresholding import conformal_threshold
from tsad_forge.models.registry import get_model

CHECK_TELEMETRY = "check_telemetry"
REVIEW_ASSET = "review_asset"

COLUMNS = [
    "start_index",
    "end_index",
    "n_samples",
    "peak_score",
    "frozen_fraction",
    "missing_fraction",
    "triage",
    "top_channels",
]

#: Share of a segment (or of the channels in one sample) that has to be affected to count.
MAJORITY = 0.5
#: More flagged samples than this means the train span does not describe the test span.
FLAGGED_WARNING = 0.2


def frozen_samples(
    values: np.ndarray, reference: np.ndarray | None = None, min_run: int = 6
) -> np.ndarray:
    """Samples where most normally-moving channels repeat one value for >= ``min_run`` samples.

    A channel counts as normally moving when at least half of its steps in ``reference`` (default:
    ``values``) change the value. Status bits and setpoints, which sit still for long stretches in
    healthy operation, are therefore ignored. NaN breaks a run.
    """
    if min_run < 2:
        raise ValueError(f"min_run must be >= 2, got {min_run}")
    values = np.asarray(values, dtype=np.float64)
    ref = values if reference is None else np.asarray(reference, dtype=np.float64)
    out = np.zeros(len(values), dtype=bool)
    if len(values) < min_run or len(ref) < 2:
        return out

    # Averaged telemetry repeats a value only up to float noise, so compare with a tolerance.
    tol = 1e-9 * np.maximum(np.nan_to_num(np.nanstd(ref, axis=0)), 1e-9)
    steps = np.abs(np.diff(ref, axis=0))
    known = np.isfinite(steps)
    moved = np.where(known, steps > tol, False).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    moving = np.flatnonzero(moved >= MAJORITY)
    if moving.size == 0:
        return out

    same = np.abs(np.diff(values[:, moving], axis=0)) <= tol[moving]  # NaN compares False
    held = np.zeros((len(values), moving.size), dtype=bool)
    for j in range(moving.size):
        for start, end in label_events(same[:, j]):
            if end - start + 1 >= min_run:
                held[start : end + 1, j] = True
    return held.mean(axis=1) >= MAJORITY


def merge_segments(flagged: np.ndarray, merge_gap: int = 0) -> list[tuple[int, int]]:
    """Half-open runs of flagged samples; runs at most ``merge_gap`` samples apart are joined."""
    merged: list[tuple[int, int]] = []
    for start, end in label_events(flagged):
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def split_by_telemetry(
    segments: list[tuple[int, int]], unusable: np.ndarray, min_run: int
) -> list[tuple[int, int]]:
    """Cut segments where the telemetry changes between live and unusable for >= ``min_run``.

    Without the cut, a fault that follows a frozen stretch disappears into one long alarm.
    """
    lasting = np.zeros(len(unusable), dtype=bool)
    for start, end in label_events(unusable):
        lasting[start:end] = end - start >= min_run
    edges = np.flatnonzero(np.diff(lasting.astype(np.int8))) + 1
    pieces = []
    for start, end in segments:
        cuts = [start, *edges[(edges > start) & (edges < end)].tolist(), end]
        pieces += list(zip(cuts[:-1], cuts[1:], strict=True))
    return pieces


def _split_index(n: int, timestamps: np.ndarray | None, train_ratio: float, train_end: str | None):
    if train_end is None:
        split = int(n * train_ratio)
    elif timestamps is None:
        raise ValueError("--train-end needs a timestamp column")
    else:
        split = int((pd.to_datetime(timestamps) < pd.Timestamp(train_end)).sum())
    if not 10 <= split < n:
        raise ValueError(f"train span has {split} of {n} samples; need at least 10 and a test span")
    return split


def detect(
    path: str | Path,
    model: str = "ewma",
    model_params: dict | None = None,
    alpha: float = 0.01,
    train_ratio: float = 0.3,
    train_end: str | None = None,
    min_run: int = 6,
    merge_gap: int = 1,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Score one CSV/parquet file and return (alarm segments, run summary).

    The train span is assumed to be normal operation; the threshold is the split-conformal
    ``1 - alpha`` quantile of its scores. A ``label`` column is ignored.
    """
    channels, timestamps, _ = read_frame(path)
    raw = channels.to_numpy(dtype=np.float64)
    split = _split_index(len(raw), timestamps, train_ratio, train_end)

    filled = interpolate_missing(raw)
    if np.isnan(filled).any():
        empty = [str(c) for c in channels.columns[np.isnan(filled).any(axis=0)]]
        raise ValueError(f"channels without any reading: {empty}")
    set_seed(seed)
    train, test = zscore_normalize(filled[:split], filled[split:])
    detector = get_model(model, seed=seed, **(model_params or {}))
    detector.fit(train)
    train_scores = check_scores(detector.score(train), split)
    scores = check_scores(detector.score(test), len(test))
    threshold = conformal_threshold(scores, alpha=alpha, calibration=train_scores)
    flagged = scores > threshold

    frozen = frozen_samples(raw[split:], reference=raw[:split], min_run=min_run)
    missing = np.isnan(raw[split:]).mean(axis=1) >= MAJORITY
    unusable = frozen | missing
    names = [str(c) for c in channels.columns]

    rows = []
    covered = np.zeros(len(test), dtype=bool)
    for start, end in split_by_telemetry(merge_segments(flagged, merge_gap), unusable, min_run):
        covered[start:end] = True
        frozen_frac = float(frozen[start:end].mean())
        missing_frac = float(missing[start:end].mean())
        deviation = np.abs(test[start:end]).mean(axis=0)
        top = np.argsort(-deviation, kind="stable")[:3]
        row = {
            "start_index": split + start,
            "end_index": split + end - 1,
            "n_samples": end - start,
            "peak_score": float(scores[start:end].max()),
            "frozen_fraction": round(frozen_frac, 3),
            "missing_fraction": round(missing_frac, 3),
            "triage": (CHECK_TELEMETRY if unusable[start:end].mean() >= MAJORITY else REVIEW_ASSET),
            "top_channels": ", ".join(names[i] for i in top),
        }
        if timestamps is not None:
            row = {
                "start": str(timestamps[split + start]),
                "end": str(timestamps[split + end - 1]),
                **row,
            }
        rows.append(row)

    flagged_share = float(flagged.mean())
    if flagged_share > FLAGGED_WARNING:
        warnings.warn(
            f"{flagged_share:.0%} of the test span is above the threshold (target on normal data: "
            f"{alpha:.0%}). The train span probably does not cover this operating regime; "
            "choose another one with --train-end or --train-ratio.",
            stacklevel=2,
        )
    summary = {
        "model": model,
        "seed": seed,
        "alpha": alpha,
        "threshold": threshold,
        "n_train": split,
        "n_test": len(test),
        "flagged_share": flagged_share,
        "n_segments": len(rows),
        "n_check_telemetry": sum(r["triage"] == CHECK_TELEMETRY for r in rows),
        # Frozen telemetry can also look normal, e.g. when it stops while the machine idles.
        "frozen_samples_without_alarm": int((frozen & ~covered).sum()),
        "missing_samples": int(missing.sum()),
        "frozen_samples_in_train": int(frozen_samples(raw[:split], min_run=min_run).sum()),
    }
    columns = COLUMNS if timestamps is None else ["start", "end", *COLUMNS]
    return pd.DataFrame(rows, columns=columns), summary
