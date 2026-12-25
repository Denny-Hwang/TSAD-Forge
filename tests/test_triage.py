"""`detect`: alarm segments must say whether the telemetry can be trusted."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsad_forge.cli import main
from tsad_forge.data.loaders.file import load_file
from tsad_forge.evaluation.protocol import zscore_normalize
from tsad_forge.evaluation.thresholding import apply_threshold
from tsad_forge.models.registry import get_model
from tsad_forge.runner.experiment import DEFAULT_CONFIG
from tsad_forge.triage import (
    CHECK_TELEMETRY,
    REVIEW_ASSET,
    SENSITIVITY_COLUMNS,
    TRAIN_WINDOWS,
    compare_windows,
    detect,
    frozen_samples,
    merge_segments,
    split_by_telemetry,
)

N, TRAIN = 600, 300
FAULT, FROZEN, GAP = (380, 410), (450, 480), (520, 540)


@pytest.fixture
def plant() -> pd.DataFrame:
    """Two moving channels and a status bit, with a fault, a frozen logger and a data gap.

    The fault and the frozen stretch sit at the same shifted level, so their scores look alike.
    """
    rng = np.random.default_rng(0)
    pressure = 8 + 0.1 * rng.standard_normal(N)
    current = 2 + 0.1 * rng.standard_normal(N)
    status = np.zeros(N)
    for start, end in (FAULT, FROZEN):
        pressure[start:end] += 3
        current[start:end] += 3
        status[start:end] = 1
    pressure[slice(*FROZEN)] = pressure[FROZEN[0]]
    current[slice(*FROZEN)] = current[FROZEN[0]]
    df = pd.DataFrame({"pressure": pressure, "current": current, "status": status})
    df.loc[GAP[0] : GAP[1] - 1, ["pressure", "current", "status"]] = np.nan
    # Interpolation bridges the gap from a shifted reading, so the gap itself raises an alarm.
    df.loc[GAP[1], ["pressure", "current"]] = [14.0, 8.0]
    df.insert(0, "timestamp", pd.date_range("2024-01-01", periods=N, freq="h").astype(str))
    return df


@pytest.fixture
def csv(plant, tmp_path):
    path = tmp_path / "plant.csv"
    plant.to_csv(path, index=False)
    return path


def _overlapping(segments, span):
    return segments[(segments.start_index < span[1]) & (segments.end_index >= span[0])]


@pytest.mark.parametrize("model", ["zscore", "ewma", "pca_t2spe"])
def test_same_looking_alarms_get_different_triage(csv, model):
    segments, summary = detect(csv, model=model, train_ratio=TRAIN / N)
    fault, frozen = _overlapping(segments, FAULT), _overlapping(segments, FROZEN)
    assert set(fault.triage) == {REVIEW_ASSET} and (fault.frozen_fraction == 0).all()
    longest = frozen.loc[frozen.n_samples.idxmax()]
    assert longest.triage == CHECK_TELEMETRY and longest.frozen_fraction > 0.5
    assert summary["n_segments"] == len(segments)


def test_data_gap_is_reported_as_telemetry(csv):
    segments, summary = detect(csv, model="zscore", train_ratio=TRAIN / N)
    gap = _overlapping(segments, GAP)
    assert set(gap.triage) == {CHECK_TELEMETRY} and gap.missing_fraction.max() > 0.5
    assert summary["missing_samples"] == GAP[1] - GAP[0]


def test_frozen_logger_at_a_normal_level_is_still_counted(plant, tmp_path):
    calm = plant.copy()
    calm[["pressure", "current", "status"]] = [8.0, 2.0, 0.0]
    rng = np.random.default_rng(1)
    calm["pressure"] += 0.1 * rng.standard_normal(N)
    calm["current"] += 0.1 * rng.standard_normal(N)
    calm.loc[450:479, ["pressure", "current"]] = [8.0, 2.0]
    path = tmp_path / "calm.csv"
    calm.to_csv(path, index=False)
    segments, summary = detect(path, model="zscore", train_ratio=TRAIN / N)
    assert _overlapping(segments, (450, 480)).empty
    assert summary["frozen_samples_without_alarm"] == 30


def test_frozen_samples_ignores_status_channels_and_short_runs():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.standard_normal(100), np.zeros(100)])
    assert not frozen_samples(x).any()  # a constant status bit alone is not frozen telemetry
    x[20:25, 0] = 1.0
    assert not frozen_samples(x, min_run=6).any()
    x[40:46, 0] = 1.0
    assert np.flatnonzero(frozen_samples(x, min_run=6)).tolist() == list(range(40, 46))
    x[42, 0] = np.nan
    assert not frozen_samples(x, min_run=6).any()
    with pytest.raises(ValueError):
        frozen_samples(x, min_run=1)


def test_frozen_samples_tolerates_averaging_noise():
    x = np.random.default_rng(0).standard_normal((60, 1))
    x[30:40, 0] = 8.39
    x[31:40:2, 0] += 1e-15  # what an hourly mean of a constant looks like
    assert frozen_samples(x)[30:40].all()


def test_merge_segments():
    flagged = np.array([1, 1, 0, 1, 0, 0, 1], dtype=bool)
    assert merge_segments(flagged) == [(0, 2), (3, 4), (6, 7)]
    assert merge_segments(flagged, merge_gap=1) == [(0, 4), (6, 7)]


def test_fault_right_after_a_frozen_stretch_is_not_swallowed(plant, tmp_path):
    rng = np.random.default_rng(2)
    plant.loc[480:509, "pressure"] = 11 + 0.1 * rng.standard_normal(30)
    plant.loc[480:509, "current"] = 5 + 0.1 * rng.standard_normal(30)
    path = tmp_path / "chain.csv"
    plant.to_csv(path, index=False)
    segments, _ = detect(path, model="zscore", train_ratio=TRAIN / N)
    chain = _overlapping(segments, (450, 510))
    assert chain.triage.tolist() == [CHECK_TELEMETRY, REVIEW_ASSET]
    assert chain.start_index.tolist() == [450, 480]


def test_split_by_telemetry_ignores_short_dropouts():
    unusable = np.zeros(30, dtype=bool)
    unusable[[3, 4]] = True
    unusable[10:20] = True
    assert split_by_telemetry([(0, 30)], unusable, 6) == [(0, 10), (10, 20), (20, 30)]
    assert split_by_telemetry([(12, 15)], unusable, 6) == [(12, 15)]


def test_warns_when_train_span_does_not_cover_the_regime(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(400)
    x[120:] += 20
    path = tmp_path / "shift.csv"
    pd.DataFrame({"x": x}).to_csv(path, index=False)
    with pytest.warns(UserWarning, match="train span"):
        detect(path, model="zscore")


def test_train_end(csv, plant):
    _, summary = detect(csv, model="zscore", train_end=plant.timestamp[200])
    assert summary["n_train"] == 200
    with pytest.raises(ValueError, match="train span"):
        detect(csv, train_end="2020-01-01")
    plant.drop(columns="timestamp").to_csv(csv, index=False)
    with pytest.raises(ValueError, match="timestamp"):
        detect(csv, train_end="2024-01-05")


def test_channel_without_readings_is_an_error(plant, csv):
    plant["dead"] = np.nan
    plant.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="dead"):
        detect(csv)


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli(csv, tmp_path, capsys, suffix):
    out = tmp_path / "out" / f"segments{suffix}"
    assert main(["detect", str(csv), "--train-ratio", "0.5", "--out", str(out)]) == 0
    assert "alarm segment(s)" in capsys.readouterr().out
    rows = json.loads(out.read_text())["segments"] if suffix == ".json" else pd.read_csv(out)
    assert len(rows) and {"start", "end", "triage"} <= set(pd.DataFrame(rows).columns)
    assert main(["detect", str(csv), "--out", str(tmp_path / "x.txt")]) == 2


def test_load_file_still_interpolates(csv):
    ds = load_file(csv, train_ratio=0.5)
    assert np.isfinite(ds.test).all() and ds.meta["has_labels"] is False


@pytest.mark.parametrize("model", ["ewma", "sub_pca"])
def test_detect_flags_what_the_default_protocol_flags(csv, model):
    """`detect` and `run` must agree on alignment, threshold and which side of it alarms."""
    ds = load_file(csv, train_ratio=TRAIN / N)
    train, test = zscore_normalize(ds.train, ds.test)
    detector = get_model(model, score_alignment=DEFAULT_CONFIG["score_alignment"]).fit(train)
    threshold, flags = apply_threshold(
        detector.score(test), train_scores=detector.score(train), **DEFAULT_CONFIG["threshold"]
    )
    _, summary = detect(csv, model=model, train_ratio=TRAIN / N)
    assert summary["threshold"] == threshold
    assert summary["flagged_share"] == flags.mean()


# --- train-window sensitivity ---

DIP, FAULT2, HOT = (700, 724), (1000, 1030), (1120, 1150)


@pytest.fixture
def pump(tmp_path):
    """The normal span (600 h) holds a hot spell near its end, at 438-485.

    A window without the hot spell finds temperature alarms far more unusual than one with it.
    """
    rng = np.random.default_rng(0)
    n = 1300
    flow = 20 + rng.normal(scale=0.5, size=n)
    temperature = 40 + rng.normal(scale=0.5, size=n)
    temperature[438:486] += 6
    flow[slice(*DIP)] -= 2
    temperature[840:888] += 5.5  # hot again: normal with the full span, news to the first half
    flow[slice(*FAULT2)] -= 6
    temperature[slice(*HOT)] += 7
    path = tmp_path / "pump.csv"
    timestamp = pd.date_range("2024-01-01", periods=n, freq="h").astype(str)
    pd.DataFrame({"timestamp": timestamp, "flow": flow, "temperature": temperature}).to_csv(
        path, index=False
    )
    return path


def test_sensitivity_shows_which_alarms_depend_on_the_train_window(pump):
    plain, _ = detect(pump, train_end="2024-01-26")
    segments, summary = detect(pump, train_end="2024-01-26", train_sensitivity=True)
    pd.testing.assert_frame_equal(segments[plain.columns], plain)  # the list itself is unchanged

    sens = summary["train_sensitivity"]
    assert [w["window"] for w in sens["windows"]] == list(TRAIN_WINDOWS)
    assert sens["n_windows_counted"] == 4
    fault = _overlapping(segments, FAULT2).iloc[0]
    assert (fault.windows_held, fault["rank"], fault.rank_max) == (4, 1, 2)
    # Barely sampled hot spell -> high threshold in "first 3/4" -> the small dip drops out.
    dip = _overlapping(segments, DIP)
    assert (dip.windows_held == 3).all()
    # The hot alarm ranks last with the full span and first when training never saw the heat.
    hot = _overlapping(segments, HOT).iloc[0]
    assert hot["rank"] == len(segments) and hot.rank_min == 1
    assert sens["n_pairs_reordered"] > 0

    first_half = sens["windows"][0]
    assert (first_half["train_start_index"], first_half["train_end_index"]) == (0, 299)
    assert first_half["alarms_not_in_list"] >= 1
    assert sens["n_segments_held_in_all"] == (segments.windows_held == 4).sum() < len(segments)


def test_compare_train_end_uses_the_given_dates(pump):
    segments, summary = detect(
        pump, train_end="2024-01-26", compare_train_ends=["2024-01-19", "2024-01-26"]
    )
    before_heat, same = summary["train_sensitivity"]["windows"]
    assert (before_heat["n_train"], same["n_train"]) == (432, 600)
    assert same["alarms_held"] == len(segments)
    assert same["pairs_reordered"] == same["alarms_not_in_list"] == 0
    assert before_heat["pairs_reordered"] > 0


def test_train_windows_never_reach_the_judged_span(pump, tmp_path):
    with pytest.raises(ValueError, match="later than the end of the train span"):
        detect(pump, train_end="2024-01-26", compare_train_ends=["2024-01-27"])
    with pytest.raises(ValueError, match="need at least"):
        detect(pump, train_end="2024-01-26", compare_train_ends=["2024-01-01 05:00"])
    with pytest.raises(ValueError, match="first half"):
        detect(pump, train_end="2024-01-01 15:00", train_sensitivity=True)
    detect(pump, model="sub_pca", train_ratio=0.05)  # 65 samples suffice, their half does not
    with pytest.raises(ValueError, match="sub_pca failed on train window 'first half'"):
        detect(pump, model="sub_pca", train_ratio=0.05, train_sensitivity=True)
    bare = tmp_path / "bare.csv"
    pd.read_csv(pump).drop(columns="timestamp").to_csv(bare, index=False)
    with pytest.raises(ValueError, match="timestamp"):
        detect(bare, compare_train_ends=["2024-01-19"])
    segments, _ = detect(bare, train_sensitivity=True)  # the default windows need no timestamp
    assert set(SENSITIVITY_COLUMNS) <= set(segments.columns)


def test_compare_windows_counts_holds_and_order():
    def series(first, second, elsewhere=0.0):
        x = np.zeros(20)
        x[0:4], x[6:8], x[12] = first, second, elsewhere
        return x

    spans = [(0, 4), (6, 8)]
    scores = series(9, 5)
    flagged = scores > 0
    half = series([1, 1, 0, 0], 0, 1) > 0
    tied, swapped = series(7, 7), series(4, 6)
    others = {
        "half": (half, tied),  # first alarm keeps 2 of 4 samples, second loses both, one is new
        "swapped": (flagged, swapped),
        "floods": (np.ones(20, dtype=bool), scores),  # confirms anything, so it is not counted
    }
    table, summary = compare_windows(spans, flagged, scores, others)
    assert table.windows_held.tolist() == [2, 1]
    assert table[["rank", "rank_min", "rank_max"]].to_numpy().tolist() == [[1, 1, 2], [2, 1, 2]]
    assert [w["counted"] for w in summary["windows"]] == [True, True, False]
    assert [w["alarms_held"] for w in summary["windows"]] == [1, 2, 2]
    assert [w["alarms_not_in_list"] for w in summary["windows"]] == [1, 0, 0]
    assert [w["pairs_reordered"] for w in summary["windows"]] == [0, 1, 0]  # a tie is no swap
    assert summary["n_segments_held_in_all"] == 1
    assert (summary["n_pairs"], summary["n_pairs_reordered"]) == (1, 1)


def test_compare_windows_without_alarms_or_usable_windows():
    quiet, scores = np.zeros(5, dtype=bool), np.zeros(5)
    table, summary = compare_windows([], quiet, scores, {"w": (~quiet, scores)})
    assert table.empty and list(table.columns) == SENSITIVITY_COLUMNS
    assert summary["n_windows_counted"] == summary["n_segments_held_in_all"] == 0
    # With no window left to count, "held in all" must not turn true by default.
    _, summary = compare_windows([(0, 5)], ~quiet, scores, {"w": (~quiet, scores)})
    assert summary["n_segments_held_in_all"] == 0


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli_sensitivity(pump, tmp_path, capsys, suffix):
    out = tmp_path / f"segments{suffix}"
    args = ["detect", str(pump), "--train-end", "2024-01-26", "--out", str(out)]
    assert main([*args, "--train-sensitivity", "--compare-train-end", "2024-01-19"]) == 0
    text = capsys.readouterr().out
    assert "until 2024-01-19" in text and "change order" in text
    if suffix == ".json":
        payload = json.loads(out.read_text())
        assert payload["summary"]["train_sensitivity"]["n_windows"] == 5
        rows = pd.DataFrame(payload["segments"])
    else:
        rows = pd.read_csv(out)
    assert set(SENSITIVITY_COLUMNS) <= set(rows.columns)
    assert main(args) == 0  # without the flags nothing is added
    assert "train window" not in capsys.readouterr().out


def test_cli_says_when_no_window_can_confirm_an_alarm(tmp_path, capsys):
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    x[200:] += 50  # the machine never returns to the regime it was trained on
    path = tmp_path / "moved.csv"
    pd.DataFrame({"x": x}).to_csv(path, index=False)
    with pytest.warns(UserWarning, match="train span"):
        assert main(["detect", str(path), "--train-ratio", "0.5", "--train-sensitivity"]) == 0
    text = capsys.readouterr().out
    assert "not counted" in text and "hold in all" not in text


# --- scripts/detect_sensitivity.py (the table in docs/detect.md) ---


def _script():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "detect_sensitivity", root / "scripts" / "detect_sensitivity.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


def test_sensitivity_script_uses_the_notebook_data():
    root, script = _script()
    notebook = json.loads((root / "notebooks" / "ch09_industrial.ipynb").read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    (cell,) = [c for c in cells if "pump.to_csv" in c]
    namespace = {"np": np, "pd": pd}
    exec(cell.replace('pump.to_csv("/tmp/pump.csv", index=False)', ""), namespace)
    pd.testing.assert_frame_equal(script.pump(), namespace["pump"])


def test_sensitivity_script_separates_window_and_seed_changes(tmp_path):
    _, script = _script()
    path = tmp_path / "pump.csv"
    script.pump().to_csv(path, index=False)
    row = script.measure("ewma", path)
    assert row["fault_listed"] and row["frozen_as_telemetry"]
    assert row["windows"]["n_pairs_reordered"] > 0
    # ewma draws no random numbers, so another seed changes nothing.
    assert row["seeds"]["n_pairs_reordered"] == 0
    assert row["seeds"]["n_segments_held_in_all"] == row["n_alarms"]
    assert "`ewma` (gen1)" in script.table([row])
