import numpy as np

from tsad_forge.evaluation.events import event_outcomes, label_events


def test_label_events():
    assert label_events(np.array([0, 1, 1, 0, 0, 1, 0, 1, 1])) == [(1, 3), (5, 6), (7, 9)]
    assert label_events(np.zeros(5)) == []


def test_hits_delay_and_false_alarms():
    labels = np.zeros(40, dtype=int)
    labels[10:20] = 1  # event A, length 10
    labels[30:34] = 1  # event B, length 4 (missed)
    scores = np.zeros(40)
    scores[14:17] = 1.0  # hits A, first predicted sample 4 after the start
    scores[2] = 1.0  # false alarm
    scores[24:26] = 1.0  # false alarm (one segment)
    out = event_outcomes(scores, labels, threshold=0.5)
    a, b = out["events"]
    assert a["hit"] and a["delay_frac"] == 0.4 and a["length"] == 10
    assert not b["hit"] and b["delay_frac"] is None
    assert out["false_alarm_segments"] == 2 and out["n"] == 40


def test_alarm_touching_an_event_is_not_false():
    labels = np.zeros(10, dtype=int)
    labels[4:6] = 1
    scores = np.zeros(10)
    scores[3:5] = 1.0  # starts just before the event but overlaps it
    assert event_outcomes(scores, labels, 0.5)["false_alarm_segments"] == 0
