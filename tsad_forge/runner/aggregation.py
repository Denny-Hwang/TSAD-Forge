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

The UCR archive also repeats itself: 200 of its 250 series are an original recording or a
distorted / noisy copy of one, with the same training length and the same labelled anomaly
(``data/ucr_families.json``, from the file names). Copies are averaged into one unit, so pooled
means, rank averages, bootstrap intervals and the Friedman test do not treat them as independent
evidence (``merge_variant_families``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd

DEFAULT_OVERLAP_FILE = Path("benchmarks/dataset_overlap.json")
UCR_FAMILIES_FILE = Path(__file__).resolve().parents[1] / "data" / "ucr_families.json"
_TSB_RE = re.compile(r"^\d+_([A-Za-z0-9]+)_")

# License gate. TSB-AD is curated from ~40 public datasets whose terms differ, and the TSB-AD
# repository's Apache-2.0 license does not cover them (it ships Yahoo S5 and SWaT samples, both
# access-restricted as standalone datasets). A TSB-AD entity enters the leaderboards only if
# its source dataset is one whose license we have documented in docs/datasets/ (the standalone
# loaders). Every other source is excluded until its license has been verified and added here.
LICENSE_VERIFIED_TSB_SOURCES = frozenset({"ucr", "smd", "nab", "smap", "msl", "mgab", "psm"})


@dataclass(frozen=True)
class EntityFilter:
    """Which entities count: no duplicated series, and (license_gate) no unverified TSB-AD source."""

    duplicates: frozenset = frozenset()
    license_gate: bool = True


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


def load_entity_filter(
    overlap_file: str | Path | None = None, license_gate: bool = True
) -> EntityFilter:
    """Filter for the primary aggregate; ``overlap_file=None`` applies only the license gate."""
    dups = load_overlap_exclusions(overlap_file) if overlap_file else set()
    return EntityFilter(frozenset(dups), license_gate)


@cache
def _ucr_family_of() -> dict[int, int]:
    """UCR archive index -> smallest index of its variant family (multi-member families only)."""
    families = json.loads(UCR_FAMILIES_FILE.read_text())["families"]
    return {i: min(f) for f in families for i in f}


def _ucr_index(channel: str) -> int | None:
    m = re.match(r"(\d{1,3})(?:_UCR_Anomaly_|$)", str(channel))
    return int(m.group(1)) if m else None


def merge_variant_families(df: pd.DataFrame) -> pd.DataFrame:
    """Relabel UCR variants of one recording to a shared ``entity`` (needs an entity column).

    Downstream pivots average rows with the same entity, so a family becomes the mean of its
    members. A series whose siblings are not in ``df`` keeps its own label.
    """
    ucr = df["dataset"].astype(str) == "ucr"
    if not ucr.any():
        return df
    index = df.loc[ucr, "channel"].map(_ucr_index)
    family = index.map(_ucr_family_of())
    n_members = index.groupby(family).transform("nunique")
    merge = n_members[n_members > 1].index
    df = df.copy()
    df.loc[merge, "entity"] = [f"ucr/family-{int(f):03d}" for f in family.loc[merge]]
    return df


def is_license_verified(dataset: str, channel: str = "all") -> bool:
    """False for TSB-AD entities whose source dataset has no documented license here."""
    if not str(dataset).startswith("tsb_ad_"):
        return True
    return source_group(dataset, channel) in LICENSE_VERIFIED_TSB_SOURCES


def drop_duplicated_entities(
    df: pd.DataFrame, exclusions: EntityFilter | set[tuple[str, str]] | None
) -> pd.DataFrame:
    """Apply an entity filter to a results frame; a bare set means "duplicates only".

    No-op without a filter. Rows are matched on their (dataset, channel) pair.
    """
    if not exclusions:
        return df
    flt = (
        exclusions
        if isinstance(exclusions, EntityFilter)
        else EntityFilter(frozenset(exclusions), False)
    )
    pairs = list(zip(df["dataset"].astype(str), df["channel"].astype(str), strict=True))
    drop = pd.Series(
        [
            (p in flt.duplicates) or (flt.license_gate and not is_license_verified(*p))
            for p in pairs
        ],
        index=df.index,
    )
    return df.loc[~drop]
