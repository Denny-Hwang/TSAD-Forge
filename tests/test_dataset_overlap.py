"""scripts/check_dataset_overlap.py -- copies are found, look-alikes are not."""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "check_dataset_overlap",
    Path(__file__).resolve().parents[1] / "scripts" / "check_dataset_overlap.py",
)
ov = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ov)


def _series(values, train_end, anomaly=None):
    x = np.asarray(values, dtype=float)
    x = x.reshape(len(x), -1)
    labels = np.zeros(len(x) - train_end, dtype=int)
    if anomaly:
        labels[anomaly[0] - train_end : anomaly[1] - train_end] = 1
    return ov.Series(x, labels, train_end)


def _telegraph(seed, n=20000, p=0.02):
    """On/off signal: thousands of samples share each of its two values."""
    return (np.cumsum(np.random.default_rng(seed).random(n) < p) % 2).astype(float)


def test_copy_of_a_signal_with_few_distinct_values_is_found():
    x = _telegraph(0)
    assert (x == x[0]).sum() > 3000  # the old search gave up above 3,000 start positions
    info = ov.match(_series(x[7:], 3000, (9000, 9100)), _series(x, 5000, (9007, 9107)))
    assert info["offset"] == 7 and info["equal_frac"] == 1.0
    assert info["label_agreement"] == 1.0 and ov.is_confirmed(info)


def test_unrelated_on_off_signals_do_not_match():
    a, b = _telegraph(1), _telegraph(2)
    assert ov.match(_series(a, 3000), _series(b, 3000)) is None


def test_signals_that_rest_on_one_value_are_not_copies():
    # 99.8% of the samples agree, but the two never move at the same time
    a, b = np.zeros(20000), np.zeros(20000)
    a[1000::1000] = 1.0
    b[1500::1000] = 1.0
    a[4000:4040] = b[4000:4040] = np.arange(40)
    assert ov.match(_series(a, 3000), _series(b, 3000)) is None


def test_periodic_signal_uses_the_offset_that_fits_everywhere():
    x = np.tile(np.r_[np.zeros(50), np.ones(50)], 200)
    x[15000:15040] = np.linspace(2, 3, 40)
    info = ov.match(_series(x[300:], 2000), _series(x, 2000))
    assert info["offset"] == 300 and info["equal_frac"] == 1.0


def test_multivariate_copy_needs_every_column():
    rng = np.random.default_rng(0)
    command = _telegraph(3)
    a = np.c_[rng.normal(size=20000), command]
    b = np.c_[rng.normal(size=20000), command]  # same command channel, different telemetry
    assert ov.match(_series(a, 3000), _series(b, 3000)) is None
    assert ov.match(_series(a[100:], 3000), _series(a, 3000))["columns_equal"] == 2
    # a univariate series may be any one of the columns
    assert ov.match(_series(command, 3000), _series(b, 3000))["standalone_col"] == 1


def test_almost_constant_signal_needs_agreeing_labels():
    x = np.zeros(8000)
    x[6000:] = 1.0
    truth = _series(x, 2000, (5900, 6000))
    same = ov.match(_series(x, 3000, (5900, 6000)), truth)
    assert same["value_changes"] == 1 and ov.is_confirmed(same)
    other = ov.match(_series(x, 3000, (4000, 4400)), truth)
    assert other is not None and not ov.is_confirmed(other)
    unlabelled = ov.match(_series(x, 3000), _series(x, 2000))
    assert unlabelled["label_agreement"] is None and not ov.is_confirmed(unlabelled)


def test_constant_series_matches_nothing():
    assert ov.match(_series(np.ones(5000), 1000), _series(np.ones(5000), 1000)) is None


def test_copy_whose_training_rows_were_cleaned():
    x = np.random.default_rng(4).normal(size=(6000, 3))
    kept = np.delete(x, np.arange(100, 2900, 28), axis=0)  # gap rows dropped from train only
    tsb = _series(kept, 1000, (len(kept) - 500, len(kept) - 400))
    info = ov.match(tsb, _series(x, 3000, (5500, 5600)))
    assert info["part"] == "test split" and info["overlap"] == 3000
    assert info["label_agreement"] == 1.0
