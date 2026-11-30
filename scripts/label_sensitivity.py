#!/usr/bin/env python
"""How much do model rankings move when label boundaries are off by a few samples?

Anomaly labels are not ground truth (Wu & Keogh, TKDE 2021): the exact start and end of an
event are a judgment call. This re-scores stored raw scores after shifting every labeled event
by +/- delta samples (random sign per event, seeded) and reports, per metric, the Spearman
rank correlation of the model ranking against the unperturbed ranking.

Only stored scores are used (no model is re-run). Default: UCR series (one event each) spread
evenly over the archive, all models found in the results directory.

    python scripts/label_sensitivity.py --results-dir benchmarks/results_full --n-series 60 \
        --shifts 0,25,100 --jobs 6 --out benchmarks/label_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tsad_forge.evaluation.metrics import compute_metrics  # noqa: E402


def shift_events(labels: np.ndarray, delta: int, seed: int) -> np.ndarray:
    """Move every labeled event by +/- delta samples (random sign per event), keep its length."""
    if delta == 0:
        return labels.copy()
    rng = np.random.default_rng(seed)
    out = np.zeros_like(labels)
    d = np.diff(np.concatenate([[0], labels, [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s, e in zip(starts, ends, strict=True):
        sh = int(delta * rng.choice([-1, 1]))
        s2 = int(np.clip(s + sh, 0, len(labels) - (e - s)))
        out[s2 : s2 + (e - s)] = 1
    return out


def _job(args):
    npz, model, channel, window, shifts = args
    z = np.load(npz)
    scores, labels = z["scores"], z["labels"].astype(int)
    seed = zlib.crc32(f"{channel}".encode())
    rows = []
    for delta in shifts:
        lab = shift_events(labels, delta, seed)
        m = compute_metrics(scores, lab, sliding_window=window)
        rows.append(
            {
                "model": model,
                "channel": channel,
                "shift": delta,
                "vus_pr": m.get("vus_pr"),
                "auc_pr": m.get("auc_pr"),
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="benchmarks/results_full")
    ap.add_argument("--dataset", default="ucr")
    ap.add_argument("--n-series", type=int, default=60)
    ap.add_argument("--shifts", default="0,25,100")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="benchmarks/label_sensitivity.json")
    args = ap.parse_args()
    shifts = [int(x) for x in args.shifts.split(",")]
    rd = Path(args.results_dir)

    runs = []
    for f in sorted(rd.glob(f"*__{args.dataset}__*__seed0__*.json")):
        j = json.loads(f.read_text())
        npz = rd / "scores" / f"{j['run_id']}.npz"
        if npz.exists():
            runs.append(
                (j["model"], j["channel"], int(j["metrics"].get("diag_vus_window", 100)), npz)
            )
    channels = sorted({c for _, c, _, _ in runs}, key=lambda c: (len(c), c))
    step = max(len(channels) // args.n_series, 1)
    keep = set(channels[::step][: args.n_series])
    jobs = [(npz, m, c, w, shifts) for m, c, w, npz in runs if c in keep]
    print(f"{len(keep)} series x {len({m for m, *_ in runs})} models, shifts {shifts}", flush=True)

    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for i, got in enumerate(ex.map(_job, jobs, chunksize=8)):
            rows.extend(got)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows).dropna(subset=["vus_pr"])
    out = {"dataset": args.dataset, "n_series": len(keep), "shifts": shifts, "metrics": {}}
    for metric in ("vus_pr", "auc_pr"):
        mean = df.pivot_table(index="model", columns="shift", values=metric, aggfunc="mean")
        corr = {int(s): float(spearmanr(mean[0], mean[s]).statistic) for s in shifts if s != 0}
        out["metrics"][metric] = {
            "mean_by_shift": mean.round(4).to_dict(orient="index"),
            "spearman_vs_unshifted": corr,
        }
        print(metric, "Spearman vs unshifted:", {k: round(v, 3) for k, v in corr.items()})
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
