"""Aggregation rules that keep the leaderboard from counting one series twice.

TSB-AD-U/M are curated from public datasets that this repository also evaluates as standalone
datasets with their official train/test splits (UCR, SMD, NAB, SMAP, MSL, MGAB). The full
profile therefore contains the same underlying series twice. ``scripts/check_dataset_overlap.py``
measures this at value level and writes ``benchmarks/dataset_overlap.json``; this module turns
that file into the rule used by the primary leaderboard:

    every underlying series is counted once -- the standalone (official-split) copy is kept,
    and TSB-AD series that are value-identical copies of it are dropped from the primary
    aggregate. TSB-AD stays available as its own protocol track (all of U and M).

Macro averages group entities by *source dataset* (``source_group``), so a TSB-AD series from
NAB and a standalone NAB series belong to the same group.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_OVERLAP_FILE = Path("benchmarks/dataset_overlap.json")
_TSB_RE = re.compile(r"^\d+_([A-Za-z0-9]+)_")


def source_group(dataset: str, channel: str = "all") -> str:
    """Source-dataset group of an entity: ``tsb_ad_*`` files map to their source (lowercase)."""
    if str(dataset).startswith("tsb_ad_"):
        m = _TSB_RE.match(str(channel))
        return m.group(1).lower() if m else str(dataset)
    return str(dataset)


def group_of_entity(entity: str) -> str:
    """Same as :func:`source_group` for a ``dataset/channel`` entity label (``#hash`` stripped)."""
    ds, _, ch = str(entity).split("#")[0].partition("/")
    return source_group(ds, ch or "all")


def load_overlap_exclusions(path: str | Path = DEFAULT_OVERLAP_FILE) -> set[tuple[str, str]]:
    """(dataset, channel) pairs of TSB-AD series that duplicate a standalone entity."""
    data = json.loads(Path(path).read_text())
    out = set()
    for row in data["pairs"]:
        ds, _, ch = row["tsb"].partition("/")
        out.add((ds, ch))
    return out


def drop_duplicated_entities(
    df: pd.DataFrame, exclusions: set[tuple[str, str]] | None
) -> pd.DataFrame:
    """Remove rows of excluded (dataset, channel) pairs; no-op without exclusions."""
    if not exclusions:
        return df
    keys = pd.MultiIndex.from_frame(df[["dataset", "channel"]].astype(str))
    return df.loc[~keys.isin(list(exclusions))]
