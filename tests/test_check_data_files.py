"""scripts/check_data_files.py — dataset-like files must not enter the repo (CLAUDE.md §10-3)."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_data_files", Path(__file__).resolve().parents[1] / "scripts" / "check_data_files.py"
)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def _touch(root, rel, size=10):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)


def test_rejects_data_extensions_and_data_dirs(tmp_path):
    for rel in ("a/series.csv", "w.npz", "data/anything.txt", "m/model.pt"):
        _touch(tmp_path, rel)
    msgs = guard.check(
        ["a/series.csv", "w.npz", "data/anything.txt", "m/model.pt"], [], 5, tmp_path
    )
    assert len(msgs) == 4


def test_rejects_large_files_but_not_small_ones(tmp_path):
    _touch(tmp_path, "docs/big.html", 6 * 1024 * 1024)
    _touch(tmp_path, "docs/small.html", 1024)
    msgs = guard.check(["docs/big.html", "docs/small.html"], [], 5, tmp_path)
    assert len(msgs) == 1 and "big.html" in msgs[0]


def test_allowlist_patterns_exempt_paths(tmp_path):
    _touch(tmp_path, "benchmarks/results/x.parquet", 6 * 1024 * 1024)
    _touch(tmp_path, "fixtures/ok.csv")
    pats = ["benchmarks/results/*", "fixtures/ok.csv"]
    assert guard.check(["benchmarks/results/x.parquet", "fixtures/ok.csv"], pats, 5, tmp_path) == []


def test_current_tree_passes():
    """The repository itself must satisfy its own rule (else the CI gate would fail on main)."""
    problems = guard.check(guard._git("ls-files"), guard.load_allowlist(), 5.0)
    assert problems == []
