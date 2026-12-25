"""How stable is the `tsad-forge detect` list, per detector, on the synthetic pump of ch09?

    python scripts/detect_sensitivity.py --models ewma,ae,usad --out /tmp/detect_sensitivity

For each detector (default settings) this repeats `detect --train-sensitivity` and, separately, the
same run with four other seeds. The second number says how much of the change is only chance.
Writes one JSON per detector to --out, so runs can be split over processes; --table prints the
markdown table in docs/detect.md from whatever is there.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from tsad_forge import triage
from tsad_forge.evaluation.thresholding import conformal_threshold
from tsad_forge.models.registry import get_model_class

TRAIN_END, SPLIT, ALPHA = "2024-01-26", 600, 0.01
FAULT, FROZEN = (1000, 1030), (1250, 1310)
SEEDS = (1, 2, 3, 4)


def pump() -> pd.DataFrame:
    """The data of notebooks/ch09_industrial.ipynb (a test keeps the two in step)."""
    rng = np.random.default_rng(0)
    n = 1500
    flow = 20 + rng.normal(scale=0.5, size=n)
    current = 8 + rng.normal(scale=0.2, size=n)
    temperature = 40 + rng.normal(scale=0.5, size=n)
    temperature[438:486] += 6
    flow[700:724] -= 2
    temperature[840:888] += 5.5
    flow[slice(*FAULT)] -= 6
    current[slice(*FAULT)] += 1.5
    temperature[1120:1150] += 7
    flow[slice(*FROZEN)], current[slice(*FROZEN)], temperature[slice(*FROZEN)] = 28.0, 11.0, 46.0
    timestamp = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"timestamp": timestamp, "flow": flow, "motor_current": current, "temperature": temperature}
    )


def measure(model: str, csv: Path) -> dict:
    """Window and seed sensitivity of one detector; each fit runs once."""
    fits: dict = {}
    score = triage._score

    def remembered(filled, window, split, name, params, seed):
        if (window, seed) not in fits:
            fits[window, seed] = score(filled, window, split, name, params, seed)
        return fits[window, seed]

    started = time.time()
    triage._score = remembered
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            segments, summary = triage.detect(
                csv, model=model, alpha=ALPHA, train_end=TRAIN_END, train_sensitivity=True
            )
        filled = pump().drop(columns="timestamp").to_numpy(dtype=np.float64)

        def run(seed: int) -> tuple[np.ndarray, np.ndarray]:
            train_scores, scores, _ = remembered(filled, (0, SPLIT), SPLIT, model, {}, seed)
            return scores >= conformal_threshold(scores, ALPHA, train_scores), scores

        spans = [
            (a - SPLIT, b - SPLIT + 1)
            for a, b in zip(segments.start_index, segments.end_index, strict=True)
        ]
        _, seeds = triage.compare_windows(spans, *run(0), {f"seed {s}": run(s) for s in SEEDS})
    finally:
        triage._score = score

    def overlapping(span: tuple[int, int]) -> pd.DataFrame:
        return segments[(segments.start_index < span[1]) & (segments.end_index >= span[0])]

    return {
        "model": model,
        "generation": get_model_class(model).generation,
        "flagged_share": summary["flagged_share"],
        "n_alarms": len(segments),
        "fault_listed": len(overlapping(FAULT)) > 0,
        "frozen_as_telemetry": bool((overlapping(FROZEN).triage == triage.CHECK_TELEMETRY).any()),
        "windows": summary["train_sensitivity"],
        "seeds": seeds,
        "seconds": round(time.time() - started, 1),
    }


def table(rows: list[dict]) -> str:
    def share(part: int, whole: int) -> str:
        return f"{part} / {whole}" if whole else "-"

    lines = [
        "| Detector | Flagged | Alarms | Hold in all windows | Hold for all seeds "
        "| Pairs reordered: windows | Pairs reordered: seeds |",
        "|---|---|---|---|---|---|---|",
    ]

    def held(result: dict, n: int) -> str:
        counted, total = result["n_windows_counted"], result["n_windows"]
        if not n or not counted:
            return "-"  # nothing to hold, or every other run flags most of the test span
        note = f" (of {counted} runs)" if counted < total else ""
        return share(result["n_segments_held_in_all"], n) + note

    for r in sorted(rows, key=lambda r: (r["generation"], r["model"])):
        w, s, n = r["windows"], r["seeds"], r["n_alarms"]
        lines.append(
            f"| `{r['model']}` ({r['generation']}) | {r['flagged_share']:.0%} | {n} "
            f"| {held(w, n)} | {held(s, n)} "
            f"| {share(w['n_pairs_reordered'], w['n_pairs'])} "
            f"| {share(s['n_pairs_reordered'], s['n_pairs'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="", help="comma-separated detector names")
    ap.add_argument("--out", type=Path, required=True, help="directory for one JSON per detector")
    ap.add_argument("--table", action="store_true", help="print the markdown table")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    for model in filter(None, args.models.split(",")):
        csv = args.out / f"{model}.csv"
        pump().to_csv(csv, index=False)
        row = measure(model, csv)
        csv.unlink()
        (args.out / f"{model}.json").write_text(json.dumps(row, indent=1) + "\n")
        print(f"{model}: {row['seconds']} s", flush=True)
    if args.table:
        print(table([json.loads(p.read_text()) for p in sorted(args.out.glob("*.json"))]))


if __name__ == "__main__":
    main()
