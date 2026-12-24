#!/usr/bin/env python
"""Static leaderboard figure for the README (the interactive charts live on the Pages site).

Reads a results directory, counts each underlying series once (benchmarks/dataset_overlap.json),
and draws the source-dataset macro mean VUS-PR per model with a stratified bootstrap 95% CI
(entities resampled within each source dataset, 1,000 draws, seed 0).

    python scripts/make_readme_figure.py --results-dir benchmarks/results_full \
        --out docs/assets/readme_leaderboard.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tsad_forge.runner.aggregation import load_entity_filter  # noqa: E402
from tsad_forge.viz.charts import GEN_COLOR  # noqa: E402
from tsad_forge.viz.leaderboard import _dataset_of, build_leaderboard  # noqa: E402


def macro_with_ci(pivot, n_boot: int = 1000, seed: int = 0):
    groups = np.array([_dataset_of(c) for c in pivot.columns])
    names = sorted(set(groups))
    idx = [np.flatnonzero(groups == g) for g in names]
    arr = pivot.to_numpy()
    rng = np.random.default_rng(seed)
    point = np.stack([np.nanmean(arr[:, ix], axis=1) for ix in idx], axis=1).mean(axis=1)
    boots = np.empty((n_boot, len(pivot)))
    for b in range(n_boot):
        boots[b] = np.stack(
            [np.nanmean(arr[:, rng.choice(ix, size=len(ix))], axis=1) for ix in idx], axis=1
        ).mean(axis=1)
    return point, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), len(names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="benchmarks/results_full")
    ap.add_argument("--overlap-file", default="benchmarks/dataset_overlap.json")
    ap.add_argument("--out", default="docs/assets/readme_leaderboard.png")
    ap.add_argument("--title-note", default="Gen0–2, CPU, 21 models")
    args = ap.parse_args()

    ex = load_entity_filter(args.overlap_file, license_gate=True)
    pivot, summary = build_leaderboard(args.results_dir, exclude=ex)
    point, lo, hi, n_groups = macro_with_ci(pivot)
    order = np.argsort(point)  # ascending so the best model is drawn on top
    labels = [str(pivot.index[i][1]) for i in order]
    gens = [str(pivot.index[i][0]) for i in order]

    fig, ax = plt.subplots(figsize=(8.2, 0.34 * len(order) + 1.6), dpi=160)
    y = np.arange(len(order))
    ax.barh(y, point[order], color=[GEN_COLOR.get(g, "#52514e") for g in gens], height=0.7)
    ax.errorbar(
        point[order], y, xerr=[point[order] - lo[order], hi[order] - point[order]],
        fmt="none", ecolor="#26252a", elinewidth=1, capsize=2,
    )  # fmt: skip
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("VUS-PR, macro mean over source datasets (95% bootstrap CI)", fontsize=8)
    ax.set_title(
        f"TSAD-Forge full profile: {args.title_note}\n"
        f"{summary.attrs['n_series']:,} series in {pivot.shape[1]:,} independent units, "
        f"{n_groups} source datasets, license-verified sources only",
        fontsize=9,
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GEN_COLOR[g]) for g in sorted(set(gens)) if g in GEN_COLOR
    ]
    ax.legend(
        handles,
        [g.replace("gen", "Gen ") for g in sorted(set(gens))],
        fontsize=7,
        loc="lower right",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(hi) * 1.05)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
