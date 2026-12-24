"""scripts/check_frozen_stretches.py -- repeated values count only where they are unusual."""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "check_frozen_stretches",
    Path(__file__).resolve().parents[1] / "scripts" / "check_frozen_stretches.py",
)
frozen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frozen)

RNG = np.random.default_rng(0)


def _audit(train, test, labels=None):
    labels = np.zeros(len(test), dtype=int) if labels is None else labels
    return frozen.audit(
        "d", "c", train.reshape(len(train), -1), test.reshape(len(test), -1), labels
    )


def test_planted_freeze_is_reported_with_its_label_share():
    test = RNG.normal(size=5000)
    test[1000:1040] = test[1000]
    labels = np.zeros(5000, dtype=int)
    labels[1030:1100] = 1
    row, events = _audit(RNG.normal(size=5000), test, labels)
    assert [(e["test_start"], e["length"]) for e in events] == [(1000, 40)]
    assert events[0]["labelled_share"] == 0.25
    assert row["frozen_samples"] == 40 and row["frozen_samples_labelled"] == 10


def test_coarse_quantisation_is_not_a_freeze():
    train, test = (np.round(RNG.normal(size=20000) * 0.8) for _ in range(2))
    _, length = frozen.runs(test)
    assert length.max() >= 6  # a fixed 6-sample rule would report this
    assert _audit(train, test)[1] == []


def test_on_off_channel_is_not_applicable():
    x = (np.arange(4000) // 500 % 2).astype(float)
    row, events = _audit(x, x)
    assert row["moving_columns"] == 0 and events == []


def test_missing_values_break_a_run():
    start, length = frozen.runs(np.array([1.0, 1.0, np.nan, np.nan, 1.0]))
    assert list(length) == [2, 1, 1, 1]
