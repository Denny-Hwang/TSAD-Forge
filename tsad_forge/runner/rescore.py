"""Recompute metrics from stored raw scores (no model is re-run).

Every run stores its anomaly scores and labels (``scores/<run_id>.npz``) next to the run JSON.
That makes two things cheap:

* **Integrity check** — recomputing the metrics from the stored scores must reproduce the
  stored numbers; a difference means the metric code changed, or a result file was edited.
* **Metric changes** — after fixing or adding a metric, re-score the whole result set from the
  scores instead of re-running every detector.

Only the metric step is repeated: the stored threshold and the stored VUS window
(``diag_vus_window``) are reused, so threshold-based and threshold-free metrics see the same
inputs as the original run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsad_forge.evaluation.metrics import DEFAULT_SLIDING_WINDOW, compute_metrics

# Reproduced from stored scores. Runtime/diagnostic fields (``diag_*``, counts) are not metrics.
SKIP_KEYS = {"n_predicted_anomalies"}

# Metrics introduced after results were first published. Their absence from an older run is not
# an integrity problem; when a run does store them, they are compared like any other metric.
ADDED_METRICS = {"vus_pr_adj"}


def _is_metric(key: str) -> bool:
    return not key.startswith("diag_") and key not in SKIP_KEYS and key != "threshold"


def rescore_run(
    json_path: str | Path, scores_dir: str | Path | None = None, tol: float = 1e-6
) -> list[dict]:
    """Rows (run_id, metric, stored, recomputed, abs_diff, ok) for one run JSON file."""
    json_path = Path(json_path)
    return rescore_record(
        json.loads(json_path.read_text()), scores_dir or json_path.parent / "scores", tol
    )


def rescore_record(j: dict, scores_dir: str | Path, tol: float = 1e-6) -> list[dict]:
    """Same for an already-loaded run record (e.g. a line of a snapshot's runs.jsonl)."""
    npz = Path(scores_dir) / f"{j['run_id']}.npz"
    if not npz.exists():
        return []
    z = np.load(npz)
    stored = j["metrics"]
    new = compute_metrics(
        z["scores"],
        z["labels"],
        threshold=stored.get("threshold"),
        sliding_window=int(stored.get("diag_vus_window", DEFAULT_SLIDING_WINDOW)),
    )
    rows = []
    for key in sorted(k for k in set(stored) | set(new) if _is_metric(k)):
        old_v, new_v = stored.get(key), new.get(key)
        if old_v is None and key in ADDED_METRICS:
            continue
        if old_v is None or new_v is None:
            diff, ok = float("nan"), False  # a metric appeared or vanished
        else:
            diff = abs(float(old_v) - float(new_v))
            ok = bool(diff <= tol)
        rows.append(
            {
                "run_id": j["run_id"],
                "model": j["model"],
                "dataset": j["dataset"],
                "channel": j["channel"],
                "metric": key,
                "stored": old_v,
                "recomputed": new_v,
                "abs_diff": diff,
                "ok": ok,
            }
        )
    return rows


def rescore_dir(
    results_dir: str | Path,
    scores_dir: str | Path | None = None,
    models: set[str] | None = None,
    limit: int | None = None,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Rescore every run JSON in ``results_dir`` (optionally filtered / capped)."""
    results_dir = Path(results_dir)
    rows: list[dict] = []
    n = 0

    def records():
        files = [
            f for f in sorted(results_dir.glob("*.json")) if f.name != "SNAPSHOT_MANIFEST.json"
        ]
        for f in files:
            try:
                yield json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
        if not files and (results_dir / "runs.jsonl").exists():  # an unpacked snapshot
            with open(results_dir / "runs.jsonl") as fh:
                for line in fh:
                    yield json.loads(line)

    for j in records():
        if "run_id" not in j or "metrics" not in j:
            continue
        if models and j.get("model") not in models:
            continue
        got = rescore_record(j, scores_dir or results_dir / "scores", tol)
        if got:
            rows.extend(got)
            n += 1
            if limit and n >= limit:
                break
    return pd.DataFrame(rows)


def summarize(report: pd.DataFrame) -> pd.DataFrame:
    """Per metric: rows compared, rows differing, largest absolute difference."""
    if report.empty:
        return pd.DataFrame(columns=["metric", "n", "n_diff", "max_abs_diff"])
    g = report.groupby("metric")
    return pd.DataFrame(
        {
            "n": g.size(),
            "n_diff": g["ok"].apply(lambda s: int((~s).sum())),
            "max_abs_diff": g["abs_diff"].max(),
        }
    ).reset_index()
