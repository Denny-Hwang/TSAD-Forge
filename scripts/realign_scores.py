"""What does the window-score alignment do to the leaderboard? (no detector is re-run)

The published snapshot stores raw point scores. A detector that wrote each window score to the
window's last point (``end``, every windowed detector except ``matrix_profile`` in v0.3) can be
undone exactly: the window scores are ``scores[window-1:]``. This script does that for every such
run, places the scores again with another alignment and recomputes VUS-PR.
``ensemble_simple`` is rebuilt from the stored scores of its members.

``matrix_profile`` was stored after taking the maximum over covering windows, which cannot be
undone. It is therefore exact under ``max`` (its v0.3 rule) and missing under ``center``.

    python scripts/realign_scores.py --results-dir <unpacked snapshot> --align max \\
        --overlap-file benchmarks/dataset_overlap.json --out realigned_max.parquet --jobs 4

    python scripts/realign_scores.py --summarize realigned_center.parquet realigned_max.parquet \\
        --json benchmarks/score_alignment.json

Takes about 15 minutes per alignment on 2 cores; ``--shard i/n`` splits the work.
"""

from __future__ import annotations

import argparse
import inspect
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from tsad_forge.evaluation.metrics import vus
from tsad_forge.models._window import window_scores_to_points
from tsad_forge.models.ensemble import _MEMBERS, rank_consensus
from tsad_forge.models.registry import get_model_class
from tsad_forge.runner.aggregation import (
    drop_duplicated_entities,
    group_of_entity,
    load_entity_filter,
    merge_variant_families,
)
from tsad_forge.runner.results import add_entity_column


def _window(model: str, params: dict) -> int | None:
    if "window" in params:
        return int(params["window"])
    p = inspect.signature(get_model_class(model).__init__).parameters.get("window")
    return None if p is None else int(p.default)


def _realign(scores: np.ndarray, model: str, params: dict, align: str) -> np.ndarray:
    """Point scores under ``align`` from stored ``end``-aligned (or pointwise) scores."""
    if get_model_class(model).native_alignment != "end":
        return scores
    T = len(scores)
    w = min(_window(model, params) or 1, T)
    if not np.all(scores[: w - 1] == scores[w - 1]):  # padding written by the end rule
        raise ValueError(f"{model}: stored scores are not end-aligned with window {w}")
    return window_scores_to_points(scores[w - 1 :], T, w, align=align)


def rescore_entity(runs: list[dict], scores_dir: Path, align: str) -> list[dict]:
    """VUS-PR of every run of one series under ``align``."""

    def load(j: dict) -> tuple[np.ndarray, np.ndarray]:
        z = np.load(scores_dir / f"{j['run_id']}.npz")
        return z["scores"], z["labels"]

    by_key = {(j["model"], j["seed"]): j for j in runs}
    rows = []
    for j in runs:
        model = j["model"]
        native = get_model_class(model).native_alignment
        params = j["config"].get("model_params") or {}
        if native is None or native == align or (native == "end" and _window(model, params) == 1):
            value = j["metrics"].get("vus_pr")  # unaffected: keep the stored value
        elif native == "max":
            value = None  # cannot be undone
        else:
            scores, labels = load(j)
            if model == "ensemble_simple":
                members = []
                for name in _MEMBERS:
                    m = by_key[(name, j["seed"] if (name, j["seed"]) in by_key else 0)]
                    p = m["config"].get("model_params") or {}
                    members.append(_realign(load(m)[0], name, p, align))
                scores = rank_consensus(members, int(j["config"].get("model_version", 1)))
            else:
                scores = _realign(scores, model, params, align)
            w = int(j["metrics"]["diag_vus_window"])
            value = vus(scores, labels, window_max=min(w, max(len(scores) // 4, 1)))[1]
        rows.append(
            {
                **{k: j[k] for k in ("model", "generation", "dataset", "channel", "seed")},
                "align": align,
                "vus_pr_stored": j["metrics"].get("vus_pr"),
                "vus_pr": value,
            }
        )
    return rows


def summarize(files: list[Path]) -> dict:
    """Mean VUS-PR per model (macro over sources, pooled over units, UCR only) per alignment."""

    def means(df: pd.DataFrame, col: str) -> dict:
        df = add_entity_column(df.assign(data_hash=df["dataset"] + df["channel"]))
        pivot = merge_variant_families(df).pivot_table(index="model", columns="entity", values=col)
        groups = [group_of_entity(c) for c in pivot.columns]
        by_source = pivot.T.groupby(groups).mean().T
        cols = {
            "macro": by_source.mean(axis=1),
            "pooled": pivot.mean(axis=1),
            "ucr": by_source.get("ucr"),
        }
        return {
            k: {str(m): round(float(x), 4) for m, x in v.sort_values(ascending=False).items()}
            for k, v in cols.items()
            if v is not None
        }

    frames = [pd.read_parquet(f) for f in files]
    out = {"v0.3": means(frames[0], "vus_pr_stored")}
    for df in frames:
        done = df.groupby("model")["vus_pr"].transform(lambda s: s.notna().all())
        out[str(df["align"].iloc[0])] = means(df[done], "vus_pr")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--summarize", type=Path, nargs="+", help="outputs of earlier runs")
    p.add_argument("--json", type=Path, default=Path("benchmarks/score_alignment.json"))
    p.add_argument("--results-dir", type=Path)
    p.add_argument("--align", choices=["end", "center", "max"])
    p.add_argument("--overlap-file", default=None)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--shard", default="0/1", help="i/n: only every n-th series, starting at i")
    args = p.parse_args()

    if args.summarize:
        payload = {
            "description": "VUS-PR of the published Gen0-2 snapshot after placing the stored "
            "window scores with one rule for every detector (scripts/realign_scores.py). v0.3 = "
            "as published: end, but max for matrix_profile, which cannot be recomputed under "
            "center from stored scores. hbos is model version 1.",
            "snapshot": "results-full-cpu-20261124",
            "vus_pr": summarize(args.summarize),
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"summary -> {args.json}")
        return
    if not (args.results_dir and args.align and args.out):
        p.error("--results-dir, --align and --out are required")

    with open(args.results_dir / "runs.jsonl") as f:
        runs = [json.loads(line) for line in f]
    # series without an anomaly in the test split have no VUS-PR
    runs = [j for j in runs if j["metrics"].get("vus_pr") is not None]
    pairs = pd.DataFrame([{"dataset": j["dataset"], "channel": j["channel"]} for j in runs])
    keep = drop_duplicated_entities(pairs, load_entity_filter(args.overlap_file)).index
    entities: dict[tuple, list[dict]] = {}
    for i in keep:
        entities.setdefault((runs[i]["dataset"], runs[i]["channel"]), []).append(runs[i])
    shard, n = (int(x) for x in args.shard.split("/"))
    work = [entities[k] for k in sorted(entities)][shard::n]
    fn = partial(rescore_entity, scores_dir=args.results_dir / "scores", align=args.align)
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = [r for part in ex.map(fn, work) for r in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out, index=False)
    print(f"{len(work)} series, {len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
