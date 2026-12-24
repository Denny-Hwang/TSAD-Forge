#!/usr/bin/env python
"""Write one row per series with the VUS-PR of every detector (seed mean).

The full run is too large for the repository, so this table is the committed evidence behind
``docs/leaderboard/full.md``: every mean and rank there can be recomputed from it.

    python scripts/export_series_table.py --results-dir <unpacked license-gated snapshot> \
        --out benchmarks/full_v04_vus_pr.csv

Columns: entity, source (group of the macro mean), unit (UCR copies of one recording share
one), ranked (0 = TSB-AD copy of a standalone series, left out), chance (VUS-PR that random
scores get), then one column per detector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tsad_forge.runner.aggregation import (  # noqa: E402
    EntityFilter,
    group_of_entity,
    load_entity_filter,
    merge_variant_families,
)
from tsad_forge.viz.leaderboard import build_leaderboard  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--overlap-file", type=Path, default=ROOT / "benchmarks/dataset_overlap.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    gate = EntityFilter(frozenset(), True)  # license gate only; copies stay, marked below
    options = {"exclude": gate, "variant_families": False}
    pivot, _ = build_leaderboard(args.results_dir, "vus_pr", **options)
    chance, _ = build_leaderboard(args.results_dir, "diag_vus_pr_chance", **options)
    copies = load_entity_filter(args.overlap_file, license_gate=True).duplicates

    table = pivot.droplevel("generation").sort_index().T
    models = list(table.columns)
    table["chance"] = chance.mean()  # same labels and buffer for every detector
    table["source"] = [group_of_entity(e) for e in table.index]
    ids = pd.DataFrame([e.split("#")[0].partition("/")[::2] for e in table.index])
    ids.columns = ["dataset", "channel"]
    table["ranked"] = [int(pair not in copies) for pair in zip(*ids.T.values, strict=True)]
    table["unit"] = merge_variant_families(ids.assign(entity=table.index))["entity"].to_numpy()
    table = table[["source", "unit", "ranked", "chance", *models]].sort_index().round(4)
    table.to_csv(args.out, index_label="entity")
    print(
        f"{len(table)} series ({table['ranked'].sum()} ranked) x {len(models)} detectors -> {args.out}"
    )


if __name__ == "__main__":
    main()
