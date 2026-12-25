"""scripts/score_multiverse.py and scripts/rank_sensitivity.py, and the tie rule of the ensemble."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from tsad_forge.evaluation.metrics import vus
from tsad_forge.models._window import window_scores_to_points
from tsad_forge.models.ensemble import ForgeEnsemble, rank_consensus

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def _script(name):
    if name == "score_multiverse":
        pytest.importorskip("numba")
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- ensemble
def test_tied_scores_share_their_average_rank():
    a = np.array([0.0, 0.0, 0.0, 5.0])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(rank_consensus([a]), [1 / 3, 1 / 3, 1 / 3, 1.0])
    np.testing.assert_allclose(rank_consensus([a, b]), [1 / 6, 1 / 3, 1 / 2, 1.0])


def test_consensus_does_not_depend_on_the_order_of_ties():
    s = np.repeat([0.0, 1.0, 0.0, 2.0], 500)  # long constant stretches, as in SMAP
    p = RNG.permutation(len(s))
    np.testing.assert_array_equal(rank_consensus([s])[p], rank_consensus([s[p]]))


def test_equal_consensus_values_stay_equal():
    """1 + 2 + 3 = 3 + 2 + 1 = 2 + 2 + 2, whatever the order in which the members are added."""
    members = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]), np.array([3.0, 2.0, 1.0])]
    n = 49  # x / n is not exact
    pad = [np.concatenate([m, np.arange(10.0, 10.0 + n - 2)]) for m in members]
    assert len(set(rank_consensus(pad)[:3])) == 1


def test_consensus_without_ties_is_the_plain_rank_transform():
    s = RNG.normal(size=300)
    np.testing.assert_allclose(rank_consensus([s]), s.argsort().argsort() / 299)


def test_version_1_ties_stay_available_for_stored_runs():
    a, b = np.array([0.0, 0.0, 1.0]), RNG.normal(size=3)
    want = (a.argsort().argsort() / 2 + b.argsort().argsort() / 2) / 2
    np.testing.assert_array_equal(rank_consensus([a, b], version=1), want)


def test_ensemble_scores_follow_its_members():
    X = RNG.normal(size=(400, 1))
    X[200:300] = X[200]
    model = ForgeEnsemble(members=("zscore", "iforest"))
    model.fit(X[:200])
    ranks = [(rankdata(m.score(X)) - 1) / 399 for m in model.models_]
    np.testing.assert_allclose(model.score(X), np.mean(ranks, axis=0))
    assert ForgeEnsemble.model_version == 2  # stored runs of version 1 keep another config hash


# ---------------------------------------------------------------- scoring
@pytest.mark.parametrize(
    "events",
    [[(40, 60)], [(0, 5), (290, 300)], [(50, 60), (64, 80), (82, 83)], [(10, 11), (150, 220)]],
)
@pytest.mark.parametrize("tied", [False, True])
def test_fast_vus_equals_the_library(events, tied):
    sm = _script("score_multiverse")
    labels = np.zeros(300, dtype=np.int64)
    for a, b in events:
        labels[a:b] = 1
    scores = RNG.normal(size=300) + labels
    if tied:
        scores = np.round(scores)
    R, NP = (x[None] for x in sm.first_flag(scores))
    ap, auc, _ = sm.fast_vus(labels, *sm.events_of(labels), 20, R, NP)
    for w in (0, 7, 20):
        roc, pr = vus(scores, labels, window_max=w)
        assert ap[0, : w + 1].mean() == pytest.approx(pr, abs=1e-12)
        assert auc[0, : w + 1].mean() == pytest.approx(roc, abs=1e-12)


@pytest.mark.parametrize("used", ["end", "center"])
def test_every_alignment_is_recovered_from_a_stored_one(used):
    sm = _script("score_multiverse")
    T, w = 200, 16
    ws = RNG.normal(size=T - w + 1)
    stored = window_scores_to_points(ws, T, w, align=used)
    out = sm.realigned(stored, "sub_knn", {"window": w}, used, with_mean=True)
    for a in ("end", "center", "max"):
        np.testing.assert_array_equal(out[a], window_scores_to_points(ws, T, w, align=a))
    want = [ws[max(t - w + 1, 0) : t + 1].mean() for t in range(T)]
    np.testing.assert_allclose(out["mean"], want)


def test_scores_that_were_not_aligned_as_recorded_are_refused():
    sm = _script("score_multiverse")
    with pytest.raises(ValueError, match="not end-aligned"):
        sm.realigned(RNG.normal(size=200), "sub_knn", {"window": 16}, "end")


@pytest.mark.parametrize("delta", [25, 100])
def test_label_shift_keeps_length_and_is_reproducible(delta):
    sm = _script("score_multiverse")
    labels = np.zeros(2000, dtype=np.int64)
    labels[500:530] = 1
    got = sm.shift_labels(labels, delta, 0, "ucr/a")
    np.testing.assert_array_equal(got, sm.shift_labels(labels, delta, 0, "ucr/a"))
    start = int(np.flatnonzero(got)[0])
    assert got.sum() == 30 and abs(start - 500) == delta


# ---------------------------------------------------------------- ranking
def _tables(tmp_path, rs):
    """'a' wins on the source with many series, 'b' on the two small ones, 'c' never."""
    base = {
        "a": {"ucr": 0.9, "psm": 0.2, "skab": 0.2},
        "b": {"ucr": 0.5, "psm": 0.7, "skab": 0.5},
        "c": {"ucr": 0.1, "psm": 0.1, "skab": 0.1},
    }
    series = [("ucr", f"s{i}") for i in range(6)] + [("psm", "s0")]
    series += [("skab", f"s{i}") for i in range(2)]
    rows, chance = [], []
    for ds, ch in series:
        for d, k in rs.LABEL:
            for w in rs.BUFFER:
                chance.append((ds, ch, d, k, w, 0.05))
                for m, v in base.items():
                    for al in ["any"] if m == "c" else rs.ALIGN:
                        rows.append((m, ds, ch, 0, al, d, k, w, v[ds]))
    names = ["dataset", "channel", "shift", "draw", "width"]
    cols = ["model", "dataset", "channel", "seed", "align", "shift", "draw", "width", "vus_pr"]
    pd.DataFrame(rows, columns=cols).to_parquet(tmp_path / "multiverse.parquet")
    pd.DataFrame(chance, columns=[*names, "chance"]).to_parquet(tmp_path / "chance.parquet")
    return rs.load(tmp_path)


def test_only_the_aggregation_reverses_a_planted_pair(tmp_path):
    rs = _script("rank_sensitivity")
    V, C, models, ents = _tables(tmp_path, rs)
    assert models == ["a", "b", "c"] and not np.isnan(V).any()
    vals, s = rs.specifications(V, C, rs.unit_tables(ents, set()))
    assert len(s) == 3360 and s["weight"].sum() == pytest.approx(1)
    assert rs.narrow_grid(s).sum() == 576
    assert rs.matches_default(s).sum() == 1
    a_first = pd.Series(vals[:, 0] > vals[:, 1]).groupby(s["aggregation"]).mean()
    assert a_first.to_dict() == {"macro": 0, "macro_no_single": 1, "pooled": 1, "mean_rank": 1}
    flips = {k: v["mean"] for k, v in rs.importance(vals, s).items()}
    assert flips.pop("aggregation") == pytest.approx(3 / 6 / 3, abs=1e-4)  # 1 of 3 pairs, 3 of 6
    assert set(flips.values()) == {0}


def test_a_series_one_detector_failed_on_is_dropped_for_all(tmp_path):
    rs = _script("rank_sensitivity")
    V, C, _, ents = _tables(tmp_path, rs)
    V[0, 2] = np.nan
    V, C, kept, out = rs.drop_failed_series(V, C, ents)
    assert out == [ents[2]] and len(kept) == V.shape[1] == len(C) == len(ents) - 1


def test_published_summary_matches_the_published_ranks():
    rs = _script("rank_sensitivity")
    out = json.loads((ROOT / "benchmarks" / "rank_sensitivity.json").read_text())
    specs = pd.read_parquet(ROOT / "benchmarks" / "rank_sensitivity_specs.parquet")
    models = list(out["detectors"])
    R, w = specs[models].to_numpy(), specs["weight"].to_numpy()
    assert len(specs) == out["n_specifications"]["all"]
    for i, r in enumerate(out["detectors"].values()):
        assert r["top3"] == pytest.approx(w @ (R[:, i] <= 3), abs=1e-4)
    default = specs[rs.matches_default(specs)][models].iloc[0]
    assert default.sort_values().index.tolist() == models
    got = rs.conclusions(-R, R, models)
    for name, share in out["conclusions"].items():
        assert share["all"] == pytest.approx(w @ got[name], abs=1e-4), name
