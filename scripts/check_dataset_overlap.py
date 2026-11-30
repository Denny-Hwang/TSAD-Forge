#!/usr/bin/env python
"""Measure how many TSB-AD series are copies of series we also evaluate as standalone datasets.

TSB-AD-U/M are curated from public datasets (UCR, SMD, NAB, SMAP, MSL, MGAB, PSM, ...). The
full leaderboard evaluates both TSB-AD and several of those source datasets, so a series can
be counted twice. This script looks for value-level matches (not file names).

Method: for each TSB-AD column, take three 32-sample anchor windows. A candidate column
matches when every anchor that falls inside the candidate's extent is found at one common
offset, and the overlapping region is equal within a tolerance for >= 99% of samples.
Standalone series are compared on train+test concatenated, because TSB-AD stores one
series and splits it by the filename's ``_tr_N_``.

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


def _cols(ds) -> list[np.ndarray]:
    x = np.concatenate([ds.train, ds.test], axis=0) if len(ds.train) else ds.test
    return [np.ascontiguousarray(x[:, j], dtype=np.float64) for j in range(x.shape[1])]


def _standalone(data_dir: Path) -> dict[str, dict[str, list[np.ndarray]]]:
    """Load every standalone entity we evaluate (train+test columns)."""
    out: dict[str, dict[str, list[np.ndarray]]] = defaultdict(dict)

    def add(key: str, name: str, fn) -> None:
        try:
            out[key][name] = _cols(fn())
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


def _anchors(v: np.ndarray) -> list[tuple[int, np.ndarray]]:
    n = len(v)
    if n < 4 * WINDOW:
        return []
    res = []
    for frac in (0.2, 0.5, 0.8):
        s = int(frac * (n - WINDOW))
        # slide to a window with variation
        for k in range(s, min(n - WINDOW, s + 2000)):
            w = v[k : k + WINDOW]
            if np.ptp(w) > 1e-9:
                res.append((k, w.copy()))
                break
    return res


def _find(c: np.ndarray, a: np.ndarray, limit: int = 3000) -> list[int]:
    cand = np.flatnonzero(np.abs(c[: len(c) - WINDOW + 1] - a[0]) <= ATOL)
    if len(cand) == 0 or len(cand) > limit:
        return []
    idx = cand[:, None] + np.arange(WINDOW)[None, :]
    ok = (np.abs(c[idx] - a[None, :]) <= ATOL).all(axis=1)
    return [int(p) for p in cand[ok]]


def match(v: np.ndarray, c: np.ndarray, anchors: list | None = None) -> dict | None:
    """Return match info if column v is (a part of / contains) column c, else None."""
    anchors = _anchors(v) if anchors is None else anchors
    if not anchors:
        return None
    offs = None
    for k, w in anchors:
        hits = [p - k for p in _find(c, w)]
        if hits:
            offs = set(hits) if offs is None else offs & set(hits)
        if offs is not None and not offs:
            offs = None
        if offs is None:
            # first anchor already failing means no match for the shared extent
            return None
    if not offs:
        return None
    off = sorted(offs)[0]
    lo, hi = max(0, off), min(len(c), off + len(v))
    if hi - lo < 4 * WINDOW:
        return None
    eq = float(np.mean(np.abs(c[lo:hi] - v[lo - off : hi - off]) <= ATOL))
    if eq < MIN_EQUAL_FRAC:
        return None
    return {"offset": int(off), "overlap": int(hi - lo), "equal_frac": round(eq, 4)}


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
            ds = load_tsb_ad(fname, variant, data_dir)
            cols = _cols(ds)
            anchor_cache = [_anchors(v) for v in cols]
            best = None
            for tname in targets:
                for ch, ccols in standalone.get(tname, {}).items():
                    for ci, c in enumerate(ccols):
                        for vi, v in enumerate(cols):
                            info = match(v, c, anchor_cache[vi])
                            if info and (best is None or info["overlap"] > best["overlap"]):
                                best = {
                                    "standalone": f"{tname}/{ch}",
                                    "standalone_col": ci,
                                    "tsb_col": vi,
                                    "tsb_len": len(v),
                                    "standalone_len": len(c),
                                    **info,
                                }
                        if best and best["equal_frac"] >= 0.999 and len(cols) == 1:
                            break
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

    summary: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        key = f"{r['tsb'].split('/')[0]}:{r['source']}"
        summary[key]["total"] += 1
        if r["has_standalone_counterpart_dataset"]:
            summary[key]["comparable"] += 1
        if r["match"]:
            summary[key]["duplicated"] += 1
    out = {
        "method": {
            "window": WINDOW,
            "atol": ATOL,
            "min_equal_frac": MIN_EQUAL_FRAC,
            "anchors": 3,
        },
        "summary": {k: dict(v) for k, v in sorted(summary.items())},
        "pairs": [r for r in rows if r["match"]],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    tot = sum(v["duplicated"] for v in summary.values())
    print(f"duplicated TSB series: {tot}; wrote {args.out}")
    for k, v in sorted(summary.items()):
        if v["comparable"]:
            print(
                f"  {k:14s} total={v['total']:4d} comparable={v['comparable']:4d} dup={v['duplicated']:4d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
