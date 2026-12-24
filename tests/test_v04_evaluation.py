"""v0.4 evaluation rules: one score alignment, chance-adjusted VUS-PR, calibrated thresholds,
UCR variant families — and the v0.3 behavior staying selectable."""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsad_forge.cli import main
from tsad_forge.evaluation.metrics import chance_adjusted, compute_metrics, vus, vus_pr_chance
from tsad_forge.evaluation.thresholding import (
    calibration_shift,
    conformal_threshold,
    dspot_threshold,
    warn_if_shifted,
)
from tsad_forge.models._window import (
    ALIGNMENTS,
    DEFAULT_ALIGNMENT,
    window_scores_to_points,
)
from tsad_forge.models.registry import get_model, get_model_class, list_models
from tsad_forge.runner.aggregation import merge_variant_families
from tsad_forge.runner.experiment import plan_experiment, resolve_config, run_experiment
from tsad_forge.runner.matrix import apply_protocol, load_profile
from tsad_forge.runner.protocols import DEFAULT_PROTOCOL, PROTOCOLS, protocol_defaults
from tsad_forge.runner.results import add_entity_column, load_all_results
from tsad_forge.viz.leaderboard import (
    FULL_SNAPSHOT_TAGS,
    adjusted_pivot,
    build_leaderboard,
    leaderboard_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
WINDOWED = ["sub_pca", "sub_knn", "lof", "ocsvm", "iforest", "hbos", "matrix_profile"]


# --- score alignment ---------------------------------------------------------


def test_alignment_positions():
    ws = np.array([1.0, 5.0, 2.0])  # T=7, window=5
    np.testing.assert_array_equal(window_scores_to_points(ws, 7, 5, "end"), [1, 1, 1, 1, 1, 5, 2])
    np.testing.assert_array_equal(
        window_scores_to_points(ws, 7, 5, "center"), [1, 1, 1, 5, 2, 2, 2]
    )
    np.testing.assert_array_equal(window_scores_to_points(ws, 7, 5, "max"), [1, 5, 5, 5, 5, 5, 2])
    with pytest.raises(ValueError, match="unknown score alignment"):
        window_scores_to_points(ws, 7, 5, "start")
    with pytest.raises(ValueError, match="window scores"):
        window_scores_to_points(ws, 9, 5)


@pytest.mark.parametrize("window", [1, 2, 7, 10])
def test_max_alignment_is_the_maximum_over_covering_windows(window):
    ws = np.random.default_rng(0).normal(size=40 - window + 1)
    expected = [ws[max(0, t - window + 1) : t + 1].max() for t in range(40)]
    np.testing.assert_array_equal(window_scores_to_points(ws, 40, window, "max"), expected)


@pytest.mark.parametrize("align", ALIGNMENTS)
def test_alignment_never_hides_a_broken_model(align):
    ws = np.ones(20)
    ws[7] = np.nan  # NaN must reach protocol.check_scores under every rule
    assert np.isnan(window_scores_to_points(ws, 24, 5, align)).any()


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(0)
    t = np.arange(900)
    x = np.sin(2 * np.pi * t / 40) + 0.1 * rng.normal(size=900)
    x[700:720] += 2.0
    return x[:500], x[500:]


@pytest.mark.parametrize("name", WINDOWED)
def test_every_windowed_detector_uses_the_shared_rule(name, series):
    """center/max/native are the same window scores placed differently, for every detector."""
    train, test = series
    pts = {
        a: get_model(name, seed=0, score_alignment=a).fit(train).score(test)
        for a in (*ALIGNMENTS, "native")
    }
    default = get_model(name, seed=0).fit(train).score(test)
    np.testing.assert_array_equal(default, pts[DEFAULT_ALIGNMENT])
    model = get_model(name, seed=0)
    w = min(model.window, len(test) // 4) if name == "matrix_profile" else model.window
    ws = pts["end"][w - 1 :]
    for a in ALIGNMENTS:
        np.testing.assert_array_equal(pts[a], window_scores_to_points(ws, len(test), w, a))
    np.testing.assert_array_equal(pts["native"], pts[get_model_class(name).native_alignment])


def test_ensemble_passes_alignment_to_its_members(series):
    train, test = series
    m = get_model("ensemble_simple", score_alignment="max").fit(train)
    assert {x.score_alignment for x in m.models_} == {"max", None}  # None: spectral_residual
    end = get_model("ensemble_simple", score_alignment="end").fit(train).score(test)
    assert not np.array_equal(m.score(test), end)


def test_pointwise_models_ignore_alignment(series):
    train, test = series
    a = get_model("zscore", score_alignment="max").fit(train)
    assert a.score_alignment is None
    np.testing.assert_array_equal(a.score(test), get_model("zscore").fit(train).score(test))
    with pytest.raises(ValueError, match="unknown score alignment"):
        get_model("sub_pca", score_alignment="middle")


def test_every_model_that_places_window_scores_declares_its_rule():
    """A new windowed detector must opt in; otherwise it would silently skip the shared rule."""
    src = ROOT / "tsad_forge" / "models"
    for path in src.rglob("*.py"):
        if path.name in ("base.py", "_window.py"):
            continue
        text = path.read_text()
        assert "window_scores_to_points" not in text, f"{path}: use self._points()"
        if "self._points(" in text:
            assert "native_alignment" in text, path


# --- protocol: defaults, identity, legacy switch ----------------------------


def test_default_protocol_is_the_default_config():
    cfg = resolve_config({})
    assert DEFAULT_PROTOCOL == "v0.4"
    for k, v in protocol_defaults().items():
        assert cfg[k] == v
    protocol_defaults()["threshold"]["alpha"] = 9  # a caller cannot change the shared defaults
    assert PROTOCOLS["v0.4"]["threshold"]["alpha"] == 0.01


def test_v03_protocol_resolves_to_the_published_config_hashes():
    """Committed lite runs must be recognised as done under --protocol v0.3."""
    done = 0
    for name, version in [("sub_pca", 1), ("matrix_profile", 1), ("zscore", 1), ("hbos", 2)]:
        plan = plan_experiment(
            {
                "model": name,
                "normalize": "zscore",
                "sliding_window": 100,
                "results_dir": str(ROOT / "benchmarks" / "results"),
                **protocol_defaults("v0.3"),
            }
        )
        assert plan.cfg["model_version"] == version
        assert plan.exists() is (version == 1), name  # hbos was re-implemented: must rerun
        done += plan.exists()
    assert done == 3


def test_alignment_enters_identity_only_when_it_changes_the_scores():
    def h(model, align, **params):
        return plan_experiment(
            {"model": model, "score_alignment": align, "model_params": params}
        ).cfg_hash

    assert h("sub_pca", "end") == h("sub_pca", "native") != h("sub_pca", "center")
    assert h("matrix_profile", "max") == h("matrix_profile", "native") != h("matrix_profile", "end")
    assert h("zscore", "center") == h("zscore", "native")  # pointwise
    assert h("knn", "center") == h("knn", "native")  # window=1
    assert h("knn", "center", window=5) != h("knn", "native", window=5)
    with pytest.raises(ValueError, match="top level"):
        h("sub_pca", "center", score_alignment="end")


def test_threshold_override_replaces_another_method():
    q = {"method": "quantile", "q": 0.99}
    assert resolve_config({"threshold": q})["threshold"] == q  # no leftover alpha
    assert resolve_config({"threshold": {"alpha": 0.05}})["threshold"]["method"] == "conformal"
    with pytest.raises(ValueError, match="needs a 'method'"):
        resolve_config({"threshold": {"q": 0.95}})


def test_profiles_follow_the_protocol(tmp_path):
    for path in (ROOT / "configs").glob("*.yaml"):
        defaults = load_profile(path).get("defaults") or {}
        if path.stem.endswith("_mps"):  # compared with the committed v0.3 CPU rows
            assert defaults["threshold"] == PROTOCOLS["v0.3"]["threshold"]
        else:
            assert "threshold" not in defaults, path
    p = tmp_path / "p.yaml"
    p.write_text("protocol: v0.3\ndefaults: {score_alignment: end}\nmodels: []\ndatasets: []\n")
    prof = load_profile(p)
    assert prof["defaults"]["threshold"]["method"] == "quantile"
    assert prof["defaults"]["score_alignment"] == "end"  # explicit keys win over the protocol
    assert apply_protocol(prof, "v0.4")["defaults"]["score_alignment"] == "center"
    assert apply_protocol(prof, None) is prof
    with pytest.raises(KeyError, match="unknown protocol"):
        protocol_defaults("v9")


@pytest.mark.parametrize(
    ("flags", "threshold", "align"),
    [
        ([], {"method": "conformal", "alpha": 0.01}, "center"),
        (["--protocol", "v0.3"], {"method": "quantile", "q": 0.99}, "native"),
        (["--threshold-q", "0.95"], {"method": "quantile", "q": 0.95}, "center"),
        (["--threshold-alpha", "0.05"], {"method": "conformal", "alpha": 0.05}, "center"),
        (
            ["--threshold", "spot", "--threshold-q", "0.001", "--score-alignment", "max"],
            {"method": "spot", "q": 0.001},
            "max",
        ),
    ],
)
def test_cli_threshold_and_alignment_flags(flags, threshold, align, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", "--model", "sub_pca", "--results-dir", str(tmp_path), *flags]) == 0
    cfg = json.loads(next(tmp_path.glob("*.json")).read_text())["config"]
    assert cfg["threshold"] == threshold
    assert cfg["score_alignment"] == align
    assert cfg["score_alignment_used"] == ("end" if align == "native" else align)


def test_cli_rejects_mismatched_threshold_flags(tmp_path):
    for flags in (
        ["--threshold", "conformal", "--threshold-q", "0.9"],
        ["--threshold", "quantile", "--threshold-alpha", "0.1"],
    ):
        with pytest.raises(SystemExit):
            main(["run", "--results-dir", str(tmp_path), *flags])


# --- chance-adjusted VUS-PR --------------------------------------------------


@pytest.mark.parametrize("window", [0, 20, 100])
def test_chance_level_matches_random_scores(window):
    labels = np.zeros(3000, dtype=int)
    for s in (200, 900, 950, 2000, 2990):
        labels[s : s + 60] = 1
    rng = np.random.default_rng(0)
    sim = np.mean([vus(rng.random(3000), labels, window)[1] for _ in range(6)])
    assert vus_pr_chance(labels, window) == pytest.approx(sim, abs=0.01)


def test_adjustment_scale():
    labels = np.zeros(1000, dtype=int)
    labels[400:450] = 1
    m = compute_metrics(labels.astype(float), labels, sliding_window=20)
    assert m["vus_pr_adj"] == chance_adjusted(m["vus_pr"], m["diag_vus_pr_chance"])
    assert chance_adjusted(1.0, 0.3) == 1.0
    assert chance_adjusted(0.3, 0.3) == 0.0
    assert chance_adjusted(0.1, 0.3) < 0  # worse than random stays visible


def _run(results_dir, model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_experiment(
            {"model": model, "results_dir": str(results_dir), **kw}, verbose=False
        )


def test_leaderboard_chance_sources_agree(tmp_path):
    """Stored chance level == recomputed from labels; dummy is only the last resort."""
    for model in ("zscore", "sub_pca", "dummy"):
        _run(tmp_path, model)
    stored, src = adjusted_pivot(tmp_path)
    assert src == {"stored": 1}
    for f in tmp_path.glob("*.parquet"):  # make them look like v0.3 results
        df = pd.read_parquet(f)
        df[~df["metric"].isin(["diag_vus_pr_chance", "vus_pr_adj"])].to_parquet(f, index=False)
    labels, src = adjusted_pivot(tmp_path)
    assert src == {"labels": 1}
    pd.testing.assert_frame_equal(stored, labels)
    for f in (tmp_path / "scores").glob("*.npz"):
        f.unlink()
    dummy, src = adjusted_pivot(tmp_path)
    assert src == {"dummy": 1}
    assert dummy.loc[("gen0", "dummy")].abs().max() == 0
    assert (dummy - stored).abs().max().max() < 0.05


def test_leaderboard_page_shows_adjustment_and_alignment(tmp_path):
    _run(tmp_path, "sub_pca")
    _run(tmp_path, "zscore")
    page = leaderboard_markdown(tmp_path)
    assert "chance-adj. mean" in page and "2611.30385" in page
    assert "All windowed detectors use `center`" in page
    _run(tmp_path, "sub_knn", score_alignment="max")
    assert "mixes score alignments" in leaderboard_markdown(tmp_path)


def test_committed_results_are_labelled_with_the_old_rule():
    df = load_all_results(ROOT / "benchmarks" / "results")
    assert set(df["score_alignment"]) == {"v0.3"}


# --- thresholds --------------------------------------------------------------


def test_default_threshold_does_not_flag_a_fixed_share_of_clean_data(tmp_path):
    rng = np.random.default_rng(0)
    csv = tmp_path / "clean.csv"
    pd.DataFrame({"value": rng.normal(size=10_000)}).to_csv(csv, index=False)

    def flagged(results_dir, **kw):
        out = _run(tmp_path / results_dir, "zscore", data=str(csv), **kw)
        return out["metrics"]["n_predicted_anomalies"]

    assert flagged("old", **protocol_defaults("v0.3")) == 70  # always 1% of 7,000 test points
    strict = {"threshold": {"method": "conformal", "alpha": 0.001}}
    assert flagged("strict", **strict) < 20 < flagged("new") < 120


def test_conformal_does_not_flag_ties_with_the_calibration_quantile():
    cal = np.zeros(500)
    assert (np.zeros(100) >= conformal_threshold(np.zeros(100), 0.01, cal)).sum() == 0


def test_dspot_uses_calibration():
    """v0.3 ignored the calibration scores: a contaminated test set raised its own threshold."""
    rng = np.random.default_rng(0)
    train, test = rng.normal(size=4000), rng.normal(size=4000)
    test[::150] += 12.0
    with_cal = dspot_threshold(test, q=1e-3, calibration=train)
    without = dspot_threshold(test, q=1e-3)
    assert with_cal < 8 < without
    assert (test[::150] >= with_cal).mean() > 0.95
    assert np.isfinite(
        dspot_threshold(test, q=1e-3, calibration=train[:20])
    )  # too short: falls back


def test_calibration_shift_warning():
    rng = np.random.default_rng(0)
    train = rng.normal(size=5000)
    same = rng.normal(size=5000)
    same[:500] += 8  # 10% anomalies are not a shift
    assert calibration_shift(train, same) == pytest.approx(0.55, abs=0.03)
    assert not warn_if_shifted(calibration_shift(train, same), "conformal")
    with pytest.warns(UserWarning, match="calibration-shift"):
        assert warn_if_shifted(calibration_shift(train, train + 3), "conformal")
    assert calibration_shift(np.zeros(10), np.zeros(10)) == 0.5  # constant scores


# --- HBOS v2 -----------------------------------------------------------------


def test_hbos_extreme_value_beats_every_training_value():
    rng = np.random.default_rng(0)
    train = rng.normal(size=5000)
    model = get_model("hbos", window=1).fit(train)
    normal, extreme = model.score(train), model.score(np.array([50.0, -50.0]))
    assert (extreme > normal.max() - 1e-12).all()
    assert (extreme > np.quantile(normal, 0.999)).all()


def test_hbos_reads_the_bin_that_histogram_filled():
    train = np.repeat(np.arange(21), 100).astype(float)  # every value sits on a bin edge
    train = np.concatenate([train, np.full(5000, 7.0)])
    s = get_model("hbos", window=1).fit(train).score(np.array([6.0, 7.0, 8.0]))
    assert s[1] < s[0] and s[1] < s[2]  # 7 is by far the most common value


# --- UCR variant families ----------------------------------------------------


def _ucr_frame(channels, model="m"):
    df = pd.DataFrame({"dataset": "ucr", "channel": channels, "data_hash": channels})
    return add_entity_column(df.assign(model=model))


def test_ucr_family_file_is_consistent():
    d = json.loads((ROOT / "tsad_forge" / "data" / "ucr_families.json").read_text())
    members = [i for f in d["families"] for i in f]
    assert len(members) == len(set(members)) and min(members) >= 1 and max(members) <= 250
    assert all(len(f) > 1 for f in d["families"])
    assert d["n_independent"] == 250 - len(members) + len(d["families"]) == 142


def test_variant_families_share_one_entity():
    df = merge_variant_families(_ucr_frame(["1", "93", "109", "2", "203"]))
    assert df["entity"].tolist() == [*["ucr/family-001"] * 3, "ucr/2", "ucr/203"]
    named = merge_variant_families(
        _ucr_frame(["001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620.txt", "109"])
    )
    assert named["entity"].nunique() == 1
    other = add_entity_column(
        pd.DataFrame({"dataset": ["smd"], "channel": ["1"], "data_hash": ["a"]})
    )
    assert merge_variant_families(other) is other


def test_family_script_groups_by_file_name(tmp_path):
    names = tmp_path / "names.txt"
    names.write_text(
        "001_UCR_Anomaly_DISTORTEDa_10_20_30.txt\n002_UCR_Anomaly_a_10_20_30.txt\n"
        "003_UCR_Anomaly_NOISEa_10_20_30.txt\n004_UCR_Anomaly_a_10_40_50.txt\n"
    )
    out = tmp_path / "f.json"
    subprocess.run(
        [sys.executable, "scripts/make_ucr_families.py", "--names", str(names), "--out", str(out)],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    d = json.loads(out.read_text())
    assert d["families"] == [[1, 2, 3]] and d["n_independent"] == 2


def test_leaderboard_counts_a_family_once(tmp_path):
    from tsad_forge.runner.results import RESULT_COLUMNS

    rows = []
    for ch, v in [("1", 0.2), ("93", 0.4), ("109", 0.6), ("2", 1.0)]:
        base = dict.fromkeys(RESULT_COLUMNS, 0) | {
            "model": "zscore",
            "generation": "gen1",
            "dataset": "ucr",
            "channel": ch,
            "data_hash": ch,
            "commit_hash": "c",
            "config_hash": "h",
            "timestamp": "2026",
        }
        rows.append(base | {"metric": "vus_pr", "value": v})
    pd.DataFrame(rows).to_parquet(tmp_path / "r.parquet")
    pivot, summary = build_leaderboard(tmp_path)
    assert pivot.shape == (1, 2)
    assert summary["mean_vus_pr"].iloc[0] == pytest.approx(0.7)  # (0.4 + 1.0) / 2
    pivot, summary = build_leaderboard(tmp_path, variant_families=False)
    assert pivot.shape == (1, 4)
    assert summary["mean_vus_pr"].iloc[0] == pytest.approx(0.55)


# --- realigning stored scores (scripts/realign_scores.py) --------------------


def test_realign_script_reproduces_a_rerun(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from realign_scores import rescore_entity

    names = ["sub_pca", "sub_knn", "iforest", "spectral_residual", "ensemble_simple", "zscore"]
    for m in names:
        _run(tmp_path / "old", m, **protocol_defaults("v0.3"))
        _run(tmp_path / "new", m, score_alignment="max")
    runs = [json.loads(f.read_text()) for f in sorted((tmp_path / "old").glob("*.json"))]
    got = {
        r["model"]: r["vus_pr"] for r in rescore_entity(runs, tmp_path / "old" / "scores", "max")
    }
    for f in (tmp_path / "new").glob("*.json"):
        j = json.loads(f.read_text())
        assert got[j["model"]] == pytest.approx(j["metrics"]["vus_pr"], abs=1e-9), j["model"]


def test_all_registered_models_accept_the_alignment_argument():
    for name in list_models():
        if get_model_class(name).native_alignment is not None:
            assert get_model(name, score_alignment="end").score_alignment == "end"


def test_full_page_never_links_unpublished_runs(tmp_path):
    """The full page names a release only when that release holds the runs it shows."""
    for model in ("zscore", "sub_pca"):
        _run(tmp_path, model)
    committed = Path(__file__).parents[1] / "benchmarks" / "results"
    for key, results_dir in (("v0.3", committed), ("v0.4", tmp_path)):
        page = leaderboard_markdown(results_dir, profile="full")
        tag = FULL_SNAPSHOT_TAGS[key]
        assert ("results fetch" in page) == (tag is not None)
        assert ("not published as a snapshot yet" in page) == (tag is None)
        assert "/benchmarks/results/" not in page  # full runs are never in the repository


def test_window_of_one_is_recorded_as_pointwise(tmp_path):
    """knn scores single points by default, so it never makes a page look mixed."""

    def used(**kw):
        return plan_experiment({"model": "knn", **kw}).cfg["score_alignment_used"]

    assert used() == used(score_alignment="native") == "pointwise"
    assert used(model_params={"window": 8}) == "center"
    assert used(model_params={"window": 8}, score_alignment="native") == "end"
    for model in ("knn", "sub_pca"):
        _run(tmp_path, model)
    assert "All windowed detectors use `center`" in leaderboard_markdown(tmp_path)
