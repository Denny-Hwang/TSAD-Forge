"""`detect`: alarm segments must say whether the telemetry can be trusted."""

import json

import numpy as np
import pandas as pd
import pytest

from tsad_forge.cli import main
from tsad_forge.data.loaders.file import load_file
from tsad_forge.triage import (
    CHECK_TELEMETRY,
    REVIEW_ASSET,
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
