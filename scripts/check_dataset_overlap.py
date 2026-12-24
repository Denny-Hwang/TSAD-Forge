#!/usr/bin/env python
"""Measure how many TSB-AD series are copies of series we also evaluate as standalone datasets.

TSB-AD-U/M are curated from public datasets (UCR, SMD, NAB, SMAP, MSL, MGAB, PSM, ...). The
full leaderboard evaluates both TSB-AD and several of those source datasets, so a series can
be counted twice. This script looks for value-level matches (not file names).

Method: take the TSB-AD column that changes value most often and three 32-sample anchor
windows in it, each containing a change. An offset is a candidate when every anchor is found
there, and it is accepted when the overlapping region is equal within a tolerance for >= 99%
of the samples, and for >= 99% of those where either series changes value. For a multivariate series *every* column has to be equal at that offset, not
only the one that was searched. Standalone series are compared on train+test concatenated,
because TSB-AD stores one series and splits it by the filename's ``_tr_N_``. If that fails,
the standalone test split alone is searched for inside the TSB-AD series (a copy whose
training rows were cleaned has no single offset).

Repeated values need care on both sides. A signal that sits on one value for thousands of
samples offers thousands of start positions, so candidates are filtered at the change inside
the anchor and no search is abandoned for having too many. And two different on/off channels
can agree by coincidence, so a match with fewer than ``MIN_CHANGES`` value changes counts only
if the test labels agree too; otherwise it is listed under ``unresolved``, not ``pairs``.

Usage: python scripts/check_dataset_overlap.py [--out benchmarks/dataset_overlap.json]
Needs the data under data/ (tsad-forge download ...). Series stay local; only the pair
list (ids, offsets, lengths) is written.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tsad_forge.data.loaders.mba import load_mba  # noqa: E402
from tsad_forge.data.loaders.mgab import load_mgab  # noqa: E402
from tsad_forge.data.loaders.nab import load_nab  # noqa: E402
from tsad_forge.data.loaders.psm import load_psm  # noqa: E402
from tsad_forge.data.loaders.smap_msl import load_msl, load_smap  # noqa: E402
from tsad_forge.data.loaders.smd import load_smd  # noqa: E402
from tsad_forge.data.loaders.tsb_ad import list_tsb_ad_files, load_tsb_ad  # noqa: E402
from tsad_forge.data.loaders.ucr import load_ucr  # noqa: E402

WINDOW = 32
ATOL = 2e-6
MIN_EQUAL_FRAC = 0.99
MIN_CHANGES = 32  # fewer value changes than this in the overlap: equality alone is weak evidence
MIN_LABEL_AGREEMENT = 0.999
SOURCE_TO_STANDALONE = {
    "UCR": ["ucr"],
    "SMD": ["smd"],
    "NAB": ["nab"],
    "SMAP": ["smap"],
    "MSL": ["msl"],
    "MGAB": ["mgab"],
    "PSM": ["psm"],
    "SVDB": ["mba"],
    "MITDB": ["mba"],
    "LTDB": ["mba"],
}
_SRC_RE = re.compile(r"^\d+_([A-Za-z0-9]+)_")


class Series(NamedTuple):
    """One evaluated series: all samples, plus where its test split starts and the test labels."""

    values: np.ndarray  # [T, D], train then test
    labels: np.ndarray  # [T - train_end]
    train_end: int


def as_series(ds) -> Series:
    x = np.concatenate([ds.train, ds.test], axis=0) if len(ds.train) else ds.test
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    return Series(x, np.asarray(ds.labels).astype(int), len(x) - len(ds.labels))


def _standalone(data_dir: Path) -> dict[str, dict[str, Series]]:
    """Load every standalone entity we evaluate (train+test)."""
    out: dict[str, dict[str, Series]] = defaultdict(dict)

    def add(key: str, name: str, fn) -> None:
        try:
            out[key][name] = as_series(fn())
        except Exception as exc:  # noqa: BLE001 - report and keep going on partial downloads
            print(f"skip {key}/{name}: {type(exc).__name__}", file=sys.stderr)

    for i in range(1, 251):
        if list((data_dir / "ucr").glob(f"{i:03d}_UCR_Anomaly_*.txt")):
            add("ucr", str(i), lambda i=i: load_ucr(i, data_dir))
    for f in sorted((data_dir / "smd" / "train").glob("machine-*.txt")):
        add("smd", f.stem, lambda m=f.stem: load_smd(m, data_dir))
    for csv in sorted((data_dir / "nab" / "data").rglob("*.csv")):
        rel = csv.relative_to(data_dir / "nab" / "data").as_posix()
        add("nab", csv.name, lambda rel=rel: load_nab(rel, data_dir))
    for key, loader in (("smap", load_smap), ("msl", load_msl)):
        # same channel files for both spacecraft; the loader rejects the wrong prefix
        for f in sorted((data_dir / "smap_msl" / "train").glob("*.npy")):
            add(key, f.stem, lambda ch=f.stem, loader=loader: loader(ch, data_dir))
    for i in range(1, 11):
        add("mgab", str(i), lambda i=i: load_mgab(i, data_dir))
    add("psm", "all", lambda: load_psm(data_dir))
    add("mba", "all", lambda: load_mba(data_dir))
    return out


def _changes(v: np.ndarray) -> np.ndarray:
    """Indices i where v[i + 1] differs from v[i]."""
    return np.flatnonzero(np.abs(np.diff(v)) > ATOL)


def _anchors(v: np.ndarray) -> list[tuple[int, np.ndarray, int]]:
    """Up to three (start, window, position of a value change inside the window)."""
    n = len(v)
    steps = _changes(v)
    if n < 4 * WINDOW or steps.size == 0:
        return []
    res = {}
    for frac in (0.2, 0.5, 0.8):
        step = int(steps[np.argmin(np.abs(steps - frac * (n - WINDOW)))])
        start = min(max(step - WINDOW // 2, 0), n - WINDOW)
        window = v[start : start + WINDOW]
        # filter on the largest step of the window: the rarest place to start a search from
        res[start] = (start, window.copy(), int(np.argmax(np.abs(np.diff(window)))))
    return list(res.values())


def _find(c: np.ndarray, window: np.ndarray, step: int = 0) -> np.ndarray:
    """Every position where ``window`` occurs in ``c`` (within ATOL)."""
    n = len(c) - WINDOW + 1
    if n <= 0:
        return np.zeros(0, dtype=int)
    pos = np.flatnonzero(
        (np.abs(c[step : step + n] - window[step]) <= ATOL)
        & (np.abs(c[step + 1 : step + 1 + n] - window[step + 1]) <= ATOL)
    )
    for k in range(WINDOW):
        if pos.size == 0:
            break
        pos = pos[np.abs(c[pos + k] - window[k]) <= ATOL]
    return pos


def _offsets(v: np.ndarray, c: np.ndarray, anchors: list) -> np.ndarray:
    """Offsets of v in c at which every anchor of v is found."""
    offs = None
    for start, window, step in anchors:
        hits = _find(c, window, step) - start
        offs = hits if offs is None else np.intersect1d(offs, hits)
        if offs.size == 0:
            break
    return np.zeros(0, dtype=int) if offs is None else offs


def _equal_at(a: np.ndarray, b: np.ndarray, off: int) -> tuple[int, float, int]:
    """(overlap length, share of equal rows, rows of ``a`` that change value)."""
    lo, hi = max(0, off), min(len(b), off + len(a))
    if hi - lo < 4 * WINDOW:
        return max(hi - lo, 0), 0.0, 0
    x, y = a[lo - off : hi - off], b[lo:hi]
    # a cheap look first: periodic signals can offer thousands of offsets
    probe = np.linspace(0, len(x) - 1, 64).astype(int)
    if (np.abs(x[probe] - y[probe]) <= ATOL).all(axis=1).mean() < 0.9:
        return hi - lo, 0.0, 0
    same = (np.abs(x - y) <= ATOL).all(axis=1)
    mine = (np.abs(np.diff(x, axis=0)) > ATOL).any(axis=1)
    theirs = (np.abs(np.diff(y, axis=0)) > ATOL).any(axis=1)
    # Two signals that rest on one value agree almost everywhere without being copies, so the
    # samples where either of them moves have to agree as well.
    moving = same[1:][mine | theirs]
    equal = min(float(same.mean()), float(moving.mean()) if moving.size else 0.0)
    return hi - lo, equal, int(mine.sum())


def _label_agreement(tsb: Series, other: Series, off: int) -> float | None:
    """Share of equal labels where both series are in their test split.

    None if neither marks an anomaly there: agreeing on "all normal" says nothing.
    """
    lo = max(other.train_end, tsb.train_end + off)
    hi = min(len(other.values), len(tsb.values) + off)
    if hi - lo < WINDOW:
        return None
    mine = tsb.labels[lo - off - tsb.train_end : hi - off - tsb.train_end]
    theirs = other.labels[lo - other.train_end : hi - other.train_end]
    if not mine.any() and not theirs.any():
        return None
    return float(np.mean(mine == theirs))


def match(tsb: Series, other: Series) -> dict | None:
    """Describe where ``tsb`` is a copy of (part of) ``other``; None if it is not.

    A univariate TSB-AD series may be any single column of ``other``. A multivariate one has to
    have the same columns, all equal at the same offset.
    """
    width, d = tsb.values.shape[1], other.values.shape[1]
    if width not in (1, d):
        return None
    lead = int(np.argmax([_changes(tsb.values[:, j]).size for j in range(width)]))
    best: dict | None = None

    def consider(off: int, col: int, overlap: int, equal: float, changes: int, part: str) -> None:
        nonlocal best
        if equal < MIN_EQUAL_FRAC:
            return
        agreement = _label_agreement(tsb, other, off)
        info = {
            "standalone_col": col,
            "tsb_col": lead,
            "columns_equal": width,
            "tsb_len": len(tsb.values),
            "standalone_len": len(other.values),
            "offset": int(off),
            "overlap": int(overlap),
            "equal_frac": round(equal, 4),
            "value_changes": changes,
            "label_agreement": None if agreement is None else round(agreement, 4),
            "part": part,
        }
        if best is None or _strength(info) > _strength(best):
            best = info

    anchors = _anchors(tsb.values[:, lead])
    pairs = [(lead, slice(None))] if width > 1 else [(j, slice(j, j + 1)) for j in range(d)]
    for col, cols in pairs:
        for off in _offsets(tsb.values[:, lead], other.values[:, col], anchors):
            overlap, equal, changes = _equal_at(tsb.values, other.values[:, cols], int(off))
            if overlap >= min(len(tsb.values), len(other.values)) // 2:
                consider(int(off), col, overlap, equal, changes, "series")
    if best is not None or len(tsb.values) < len(other.labels):
        return best

    # the standalone test split, whole, somewhere inside the TSB-AD series
    test = other.values[other.train_end :]
    for col, cols in pairs:
        for pos in _offsets(test[:, col], tsb.values[:, lead], _anchors(test[:, col])):
            if 0 <= pos <= len(tsb.values) - len(test):
                overlap, equal, changes = _equal_at(test[:, cols], tsb.values, int(pos))
                consider(other.train_end - int(pos), col, overlap, equal, changes, "test split")
    return best


def _strength(info: dict) -> tuple:
    """Prefer a signal that moves, then agreeing labels, then the longer and more exact copy."""
    moves = info["value_changes"] >= MIN_CHANGES
    return (moves, info["label_agreement"] or 0.0, info["overlap"], info["equal_frac"])


def is_confirmed(info: dict) -> bool:
    """Equal values settle it if the signal moves; an (almost) constant one also needs its labels."""
    if info["value_changes"] >= MIN_CHANGES:
        return True
    return (info["label_agreement"] or 0.0) >= MIN_LABEL_AGREEMENT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "dataset_overlap.json"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    standalone = _standalone(data_dir)
    print({k: len(v) for k, v in standalone.items()}, flush=True)

    rows = []
    for variant in ("u", "m"):
        for fname in list_tsb_ad_files(variant, data_dir):
            m = _SRC_RE.match(fname)
            src = m.group(1) if m else "?"
            targets = SOURCE_TO_STANDALONE.get(src, [])
            tsb = as_series(load_tsb_ad(fname, variant, data_dir)) if targets else None
            best = None
            for tname in targets:
                for ch, other in standalone.get(tname, {}).items():
                    info = match(tsb, other)
                    if info and (best is None or _strength(info) > _strength(best)):
                        best = {"standalone": f"{tname}/{ch}", **info}
            if len(rows) % 100 == 0:
                print(f"  ... {len(rows)} TSB-AD series compared", flush=True)
            rows.append(
                {
                    "tsb": f"tsb_ad_{variant}/{fname}",
                    "source": src,
                    "has_standalone_counterpart_dataset": bool(targets),
                    "match": best,
                }
            )
        print(f"tsb_ad_{variant}: {sum(r['tsb'].startswith(f'tsb_ad_{variant}') for r in rows)}")

    unresolved = [r for r in rows if r["match"] and not is_confirmed(r["match"])]
    pairs = [r for r in rows if r["match"] and is_confirmed(r["match"])]
    summary: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        key = f"{r['tsb'].split('/')[0]}:{r['source']}"
        summary[key]["total"] += 1
        if r["has_standalone_counterpart_dataset"]:
            summary[key]["comparable"] += 1
    for name, group in (("duplicated", pairs), ("unresolved", unresolved)):
        for r in group:
            summary[f"{r['tsb'].split('/')[0]}:{r['source']}"][name] += 1
    out = {
        "method": {
            "window": WINDOW,
            "atol": ATOL,
            "min_equal_frac": MIN_EQUAL_FRAC,
            "anchors": 3,
            "min_changes": MIN_CHANGES,
            "min_label_agreement": MIN_LABEL_AGREEMENT,
        },
        "summary": {k: dict(v) for k, v in sorted(summary.items())},
        "pairs": pairs,
        "unresolved": unresolved,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    tot = sum(v["duplicated"] for v in summary.values())
    print(f"duplicated TSB series: {tot}; unresolved: {len(unresolved)}; wrote {args.out}")
    for k, v in sorted(summary.items()):
        if v["comparable"]:
            print(
                f"  {k:14s} total={v['total']:4d} comparable={v['comparable']:4d} dup={v['duplicated']:4d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
