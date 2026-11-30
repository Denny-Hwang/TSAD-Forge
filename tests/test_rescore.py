"""results rescore: stored metrics must reproduce from stored raw scores (no model re-run)."""

import json

import pytest

from tsad_forge.cli import main
from tsad_forge.runner.experiment import run_experiment
from tsad_forge.runner.rescore import rescore_dir, summarize


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    rd = tmp_path_factory.mktemp("rescore")
    for model in ("zscore", "sub_pca"):
        run_experiment({"model": model, "data": "synthetic", "results_dir": str(rd)}, verbose=False)
    return rd


def test_stored_metrics_reproduce_from_stored_scores(results):
    report = rescore_dir(results)
    assert report["run_id"].nunique() == 2
    assert report["ok"].all(), report[~report["ok"]]
    assert {"vus_pr", "auc_pr", "event_f1"} <= set(summarize(report)["metric"])


def test_cli_flags_edited_results(results, tmp_path, capsys):
    import shutil

    rd = tmp_path / "copy"
    shutil.copytree(results, rd)
    assert main(["results", "rescore", "--results-dir", str(rd)]) == 0
    f = next(rd.glob("zscore__*.json"))
    j = json.loads(f.read_text())
    j["metrics"]["vus_pr"] = round(j["metrics"]["vus_pr"] + 0.05, 6)  # hand-edited result
    f.write_text(json.dumps(j))
    assert main(["results", "rescore", "--results-dir", str(rd)]) == 1
    assert main(["results", "rescore", "--results-dir", str(rd), "--report-only"]) == 0
    assert "differ" in capsys.readouterr().err


def test_no_scores_is_an_error(tmp_path):
    assert main(["results", "rescore", "--results-dir", str(tmp_path)]) == 1


def test_rescore_works_on_an_unpacked_snapshot(results, tmp_path):
    """A fetched snapshot has runs.jsonl instead of per-run JSON files."""
    from tsad_forge.runner.snapshot import pack_snapshot, unpack_snapshot

    snap = pack_snapshot(results, tmp_path / "snaps", "s", with_scores=True)
    dest = unpack_snapshot(snap, tmp_path / "unpacked")
    assert not list(dest.glob("[a-z]*__*.json"))
    report = rescore_dir(dest)
    assert report["run_id"].nunique() == 2 and report["ok"].all()
