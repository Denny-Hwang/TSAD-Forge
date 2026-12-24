"""`tsad-forge detect`: turn anomaly scores into a short list of segments to look at.

A score says *how unusual* a stretch is, not *whose problem* it is. A data logger that repeats its
last reading while the machine was under load looks just as unusual as a machine fault, so every
alarm segment also carries evidence about the telemetry itself:

* **frozen** -- most channels that normally move repeat the same value for ``min_run`` samples;
* **missing** -- most channels have no reading (these samples are interpolated before scoring).

``triage`` is a routing hint computed from those two fractions, not a diagnosis:
``check_telemetry`` means the segment holds too little real measurement to judge the asset,
``review_asset`` means the readings are live and someone should look at the machine.

The threshold and the scale of every channel come from the train span, so the list also depends on
which weeks were called normal. ``train_sensitivity`` repeats the run on other windows inside that
span and records which alarms stay and whether they keep their order.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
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

SENSITIVITY_COLUMNS = ["windows_held", "rank", "rank_min", "rank_max"]

#: Default alternative train windows, as fractions of the assumed-normal span.
TRAIN_WINDOWS = {
    "first half": (0.0, 0.5),
    "last half": (0.5, 1.0),
    "first 3/4": (0.0, 0.75),
    "last 3/4": (0.25, 1.0),
}

#: Share of a segment (or of the channels in one sample) that has to be affected to count.
MAJORITY = 0.5
#: More flagged samples than this means the train span does not describe the test span.
FLAGGED_WARNING = 0.2
#: Fewest samples a train span may have.
MIN_TRAIN = 10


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


def _score(
    filled: np.ndarray, window: tuple[int, int], split: int, model: str, params: dict, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit on ``filled[window]``; return (train scores, test scores, normalized test values)."""
    set_seed(seed)
    train, test = zscore_normalize(filled[slice(*window)], filled[split:])
    detector = get_model(model, seed=seed, **params)
    detector.fit(train)
    train_scores = check_scores(detector.score(train), len(train))
    return train_scores, check_scores(detector.score(test), len(test)), test


def _train_windows(
    split: int, timestamps: np.ndarray | None, defaults: bool, ends: Sequence[str]
) -> dict[str, tuple[int, int]]:
    """Alternative train windows as {name: (start, end)}, all inside ``[0, split)``.

    Staying inside the assumed-normal span means that no window trains on a segment it judges.
    """
    windows = {}
    if defaults:
        windows = {k: (int(split * a), int(split * b)) for k, (a, b) in TRAIN_WINDOWS.items()}
    for end in ends:
        if timestamps is None:
            raise ValueError("--compare-train-end needs a timestamp column")
        stop = _samples_before(timestamps, end)
        if stop > split:
            raise ValueError(
                f"--compare-train-end {end} is later than the end of the train span; pass the "
                "latest date as --train-end and compare earlier ones"
            )
        windows[f"until {end}"] = (0, stop)
    for name, (start, stop) in windows.items():
        if stop - start < MIN_TRAIN:
            raise ValueError(
                f"train window '{name}' has {stop - start} samples; need at least {MIN_TRAIN}"
            )
    return windows


def _rank(peaks: np.ndarray) -> np.ndarray:
    """1 = highest peak; ties share the better rank."""
    return 1 + (peaks[None, :] > peaks[:, None]).sum(axis=1)


def compare_windows(
    segments: list[tuple[int, int]],
    flagged: np.ndarray,
    scores: np.ndarray,
    others: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, dict]:
    """How the alarm list of one run holds up in other runs over the same test span.

    ``others`` maps a window name to its (flagged, scores). An alarm holds in a window when at
    least half of the samples that raised it are flagged there too. A window that flags at least
    half of the whole test span would confirm almost anything, so it is not counted. Ranks compare
    peak scores within one run (scores from different train windows are not on the same scale) and
    use every window.

    Returns per-segment columns (``SENSITIVITY_COLUMNS``) and a summary.
    """
    peaks = np.array([scores[a:b].max() for a, b in segments])
    n = len(segments)
    base_rank = _rank(peaks) if n else np.zeros(0, dtype=int)
    held = np.zeros(n, dtype=int)
    ranks = [base_rank]
    reordered = np.zeros((n, n), dtype=bool)
    in_list = np.zeros(len(flagged), dtype=bool)
    for a, b in segments:
        in_list[a:b] = True

    windows: list[dict] = []
    for name, (other_flagged, other_scores) in others.items():
        holds = np.zeros(n, dtype=bool)
        for i, (a, b) in enumerate(segments):
            raised = flagged[a:b]
            holds[i] = other_flagged[a:b][raised].mean() >= MAJORITY if raised.any() else False
        counted = bool(other_flagged.mean() < MAJORITY)
        held += holds & counted
        extra = [(a, b) for a, b in label_events(other_flagged) if not in_list[a:b].any()]
        row = {
            "window": name,
            "flagged_share": float(other_flagged.mean()),
            "counted": counted,
            "alarms_held": int(holds.sum()),
            "alarms_not_in_list": len(extra),
        }
        if n:
            other_peaks = np.array([other_scores[a:b].max() for a, b in segments])
            ranks.append(_rank(other_peaks))
            before, after = peaks[:, None] - peaks, other_peaks[:, None] - other_peaks
            flips = before * after < 0
            reordered |= flips
            row["pairs_reordered"] = int(flips.sum() // 2)
        else:
            row["pairs_reordered"] = 0
        windows.append(row)

    table = pd.DataFrame(
        {
            "windows_held": held,
            "rank": base_rank,
            "rank_min": np.min(ranks, axis=0),
            "rank_max": np.max(ranks, axis=0),
        },
        columns=SENSITIVITY_COLUMNS,
    )
    n_counted = sum(row["counted"] for row in windows)
    summary = {
        "n_windows": len(others),
        "n_windows_counted": n_counted,
        "n_segments_held_in_all": int((held == n_counted).sum()) if n_counted else 0,
        "n_pairs": n * (n - 1) // 2,
        "n_pairs_reordered": int(reordered.sum() // 2),
        "windows": windows,
    }
    return table, summary


def _samples_before(timestamps: np.ndarray, end: str) -> int:
    return int((pd.to_datetime(timestamps) < pd.Timestamp(end)).sum())


def _split_index(n: int, timestamps: np.ndarray | None, train_ratio: float, train_end: str | None):
    if train_end is None:
        split = int(n * train_ratio)
    elif timestamps is None:
        raise ValueError("--train-end needs a timestamp column")
    else:
        split = _samples_before(timestamps, train_end)
    if not MIN_TRAIN <= split < n:
        raise ValueError(
            f"train span has {split} of {n} samples; need at least {MIN_TRAIN} and a test span"
        )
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
    train_sensitivity: bool = False,
    compare_train_ends: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict]:
    """Score one CSV/parquet file and return (alarm segments, run summary).

    The train span is assumed to be normal operation; the threshold is the split-conformal
    ``1 - alpha`` quantile of its scores. A ``label`` column is ignored.

    ``train_sensitivity`` repeats the run on the windows in ``TRAIN_WINDOWS``;
    ``compare_train_ends`` adds windows from the start of the file to each given timestamp. Either
    one adds ``SENSITIVITY_COLUMNS`` to the segments and ``summary["train_sensitivity"]``.
    """
    channels, timestamps, _ = read_frame(path)
    raw = channels.to_numpy(dtype=np.float64)
    split = _split_index(len(raw), timestamps, train_ratio, train_end)
    windows = _train_windows(split, timestamps, train_sensitivity, compare_train_ends)

    filled = interpolate_missing(raw)
    if np.isnan(filled).any():
        empty = [str(c) for c in channels.columns[np.isnan(filled).any(axis=0)]]
        raise ValueError(f"channels without any reading: {empty}")
    params = model_params or {}
    train_scores, scores, test = _score(filled, (0, split), split, model, params, seed)
    threshold = conformal_threshold(scores, alpha=alpha, calibration=train_scores)
    flagged = scores >= threshold

    frozen = frozen_samples(raw[split:], reference=raw[:split], min_run=min_run)
    missing = np.isnan(raw[split:]).mean(axis=1) >= MAJORITY
    unusable = frozen | missing
    names = [str(c) for c in channels.columns]

    rows = []
    covered = np.zeros(len(test), dtype=bool)
    spans = split_by_telemetry(merge_segments(flagged, merge_gap), unusable, min_run)
    for start, end in spans:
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
    segments = pd.DataFrame(rows, columns=columns)
    if windows:
        others = {}
        for name, window in windows.items():
            try:
                cal, other, _ = _score(filled, window, split, model, params, seed)
            except ValueError as e:  # e.g. fewer train samples than one detector window
                raise ValueError(
                    f"{model} failed on train window '{name}' ({window[1] - window[0]} samples), "
                    f"which may be too short for it; use a longer normal span: {e}"
                ) from e
            others[name] = (
                other >= conformal_threshold(other, alpha=alpha, calibration=cal),
                other,
            )
        table, sensitivity = compare_windows(spans, flagged, scores, others)
        for row, (start, stop) in zip(sensitivity["windows"], windows.values(), strict=True):
            row.update(train_start_index=start, train_end_index=stop - 1, n_train=stop - start)
        segments = pd.concat([segments, table], axis=1)
        summary["train_sensitivity"] = sensitivity
    return segments, summary
