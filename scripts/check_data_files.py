#!/usr/bin/env python
"""Block dataset-like files from entering the repository (CLAUDE.md §10-3).

Rules, applied to files that are *added or modified* (default: against a base ref) or to
every tracked file (``--all``):

1. Data-like extensions (csv, npy, npz, pkl, h5, zip, ...) are rejected, except paths
   matching a pattern in ``.github/allowed_data_files.txt``.
2. Anything under a top-level ``data/`` or ``datasets/`` directory is rejected (``.gitignore``
   is bypassable with ``git add -f``).
3. Any file larger than ``--max-mb`` (default 5) is rejected unless allowlisted.

Result files under ``benchmarks/results/`` (parquet + JSON) are allowed by the default
allowlist; large result sets are published as release snapshots instead.

Usage:
    python scripts/check_data_files.py --base origin/main     # CI (PR diff)
    python scripts/check_data_files.py --staged               # pre-commit
    python scripts/check_data_files.py --all                  # audit the whole tree
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / ".github" / "allowed_data_files.txt"
DATA_EXTENSIONS = {
    ".csv", ".tsv", ".npy", ".npz", ".pkl", ".pickle", ".h5", ".hdf5", ".arff", ".feather",
    ".xlsx", ".xls", ".zip", ".gz", ".tgz", ".tar", ".bz2", ".7z", ".pt", ".pth", ".ckpt",
    ".safetensors", ".mat",
}  # fmt: skip
DATA_DIRS = ("data/", "datasets/")


def _git(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if line]


def load_allowlist(path: Path = ALLOWLIST) -> list[str]:
    if not path.exists():
        return []
    return [
        ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")
    ]


def allowed(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def check(files: list[str], patterns: list[str], max_mb: float, root: Path = ROOT) -> list[str]:
    problems = []
    for rel in files:
        if allowed(rel, patterns):
            continue
        p = root / rel
        if rel.startswith(DATA_DIRS):
            problems.append(f"{rel}: under a data directory (datasets are never committed)")
            continue
        if p.suffix.lower() in DATA_EXTENSIONS:
            problems.append(f"{rel}: data-like extension '{p.suffix.lower()}'")
            continue
        if p.is_file() and p.stat().st_size > max_mb * 1024 * 1024:
            problems.append(f"{rel}: {p.stat().st_size / 1024 / 1024:.1f} MB > {max_mb:g} MB")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", help="git ref to diff against (added/modified files)")
    g.add_argument("--staged", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--max-mb", type=float, default=5.0)
    args = ap.parse_args(argv)

    if args.all:
        files = _git("ls-files")
    elif args.staged:
        files = _git("diff", "--cached", "--name-only", "--diff-filter=AM")
    else:
        files = _git("diff", "--name-only", "--diff-filter=AM", f"{args.base}...HEAD")
    problems = check(files, load_allowlist(), args.max_mb)
    if problems:
        print("Dataset-like files are not allowed in this repository:", file=sys.stderr)
        for line in problems:
            print(f"  - {line}", file=sys.stderr)
        print(
            "If a file is intentional, add its path pattern to .github/allowed_data_files.txt"
            " in the same PR and explain why in the description.",
            file=sys.stderr,
        )
        return 1
    print(f"ok: {len(files)} file(s) checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
