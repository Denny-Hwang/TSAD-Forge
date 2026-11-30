"""Per-event outcomes: which anomalies a detector misses, how late it fires, and how often it
raises alarms where nothing happened.

A single score (VUS-PR) says *how much* a detector gets right, not *what kind* of anomaly it
fails on. Given a continuous score, labels and the threshold a run used, this splits the result
into the quantities a practitioner can act on:

* **event hit** -- at least one predicted sample inside the labeled event;
* **delay** -- samples from the event start to the first predicted sample, as a fraction of the
  event length (0 = at the start, 1 = at the very end);
* **false-alarm segments** -- contiguous predicted runs that overlap no labeled event.
"""

from __future__ import annotations

import numpy as np


def label_events(labels: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of 1 as half-open (start, end) index pairs."""
    lab = np.asarray(labels).astype(int)
    d = np.diff(np.concatenate([[0], lab, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def event_outcomes(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Event hits, delays and false-alarm segments for one run.

    Returns ``{"events": [{"start", "end", "length", "hit", "delay_frac"}...],
    "false_alarm_segments": int, "n": int}``; ``delay_frac`` is None for missed events.
    """
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    events = label_events(labels)
    rows = []
    for s, e in events:
        hits = np.flatnonzero(pred[s:e])
        rows.append(
            {
                "start": s,
                "end": e,
                "length": e - s,
                "hit": bool(hits.size),
                "delay_frac": float(hits[0] / (e - s)) if hits.size else None,
            }
        )
    in_event = np.zeros(len(pred), dtype=bool)
    for s, e in events:
        in_event[s:e] = True
    p = pred.astype(int)
    d = np.diff(np.concatenate([[0], p, [0]]))
    n_false = 0
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        if not in_event[a:b].any():
            n_false += 1
    return {"events": rows, "false_alarm_segments": n_false, "n": int(len(pred))}
