"""Aggregation rules: one underlying series is counted once; ranks are shown with their spread."""

import json

import numpy as np
import pandas as pd

from tsad_forge.runner.aggregation import (
    drop_duplicated_entities,
    group_of_entity,
    load_overlap_exclusions,
    source_group,
)
from tsad_forge.viz.leaderboard import _dataset_pivot, rank_robustness


def test_source_group_maps_tsb_files_to_their_source():
    assert source_group("tsb_ad_u", "001_NAB_id_1_Facility_tr_1007_1st_2014.csv") == "nab"
    assert source_group("tsb_ad_m", "057_SMD_id_1_Facility_tr_4529_1st_4629.csv") == "smd"
    assert source_group("ucr", "97") == "ucr"
    assert group_of_entity("tsb_ad_u/062_WSD_id_34_WebService_tr_3371_1st_3471.csv") == "wsd"
    assert group_of_entity("synthetic#ab12cd") == "synthetic"


def test_overlap_file_roundtrip_and_drop(tmp_path):
    f = tmp_path / "overlap.json"
    f.write_text(json.dumps({"pairs": [{"tsb": "tsb_ad_u/a.csv", "match": {}}]}))
    ex = load_overlap_exclusions(f)
    assert ex == {("tsb_ad_u", "a.csv")}
    df = pd.DataFrame(
        {
            "dataset": ["tsb_ad_u", "tsb_ad_u", "ucr"],
            "channel": ["a.csv", "b.csv", "1"],
            "v": [1, 2, 3],
        }
    )
    out = drop_duplicated_entities(df, ex)
    assert list(out["channel"]) == ["b.csv", "1"]
    assert drop_duplicated_entities(df, None) is df


def _pivot():
    rng = np.random.default_rng(0)
    cols = [f"big/{i}" for i in range(40)] + [f"small/{i}" for i in range(4)]
    idx = pd.MultiIndex.from_tuples(
        [("gen1", "a"), ("gen2", "b"), ("gen2", "c")], names=["generation", "model"]
    )
    data = rng.uniform(0.2, 0.4, size=(3, len(cols)))
    data[0, :40] += 0.3  # a wins the big dataset ...
    data[1, 40:] += 0.6  # ... b wins the small one by a lot
    return pd.DataFrame(data, index=idx, columns=cols)


def test_pooled_and_macro_ranks_can_disagree():
    p = _pivot()
    rb = rank_robustness(p, n_boot=50)
    assert rb.loc[("gen1", "a"), "rank_pooled"] == 1  # entity count dominates the pooled mean
    macro = _dataset_pivot(p).mean(axis=1)
    assert macro.idxmax() == ("gen2", "b")  # each source counts once
    assert rb.loc[("gen2", "b"), "rank_macro"] == 1
    # ranks come with a spread, not a bare ordering
    assert {"lodo_best", "lodo_worst", "boot_lo", "boot_hi", "p_top3"} <= set(rb.columns)
    assert (rb["boot_lo"] <= rb["boot_hi"]).all()


def test_license_gate_keeps_only_documented_tsb_sources():
    from tsad_forge.runner.aggregation import EntityFilter, is_license_verified

    assert is_license_verified("ucr", "5") and is_license_verified("smd", "machine-1-1")
    assert is_license_verified("tsb_ad_u", "001_NAB_id_1_Facility_tr_1007_1st_2014.csv")
    for src in ("YAHOO", "SWaT", "WSD", "Exathlon"):
        assert not is_license_verified("tsb_ad_u", f"001_{src}_id_1_X_tr_5_1st_9.csv")

    df = pd.DataFrame(
        {
            "dataset": ["tsb_ad_u", "tsb_ad_u", "tsb_ad_u", "ucr"],
            "channel": [
                "001_YAHOO_id_1_X_tr_5_1st_9.csv",  # unverified source -> dropped
                "002_NAB_id_2_X_tr_5_1st_9.csv",  # verified source, but a duplicate -> dropped
                "003_NAB_id_3_X_tr_5_1st_9.csv",  # kept
                "1",
            ],
        }
    )
    flt = EntityFilter(frozenset({("tsb_ad_u", "002_NAB_id_2_X_tr_5_1st_9.csv")}), True)
    assert list(drop_duplicated_entities(df, flt)["channel"]) == [
        "003_NAB_id_3_X_tr_5_1st_9.csv",
        "1",
    ]
    only_gate = drop_duplicated_entities(df, EntityFilter(frozenset(), True))
    assert len(only_gate) == 3  # the license gate alone keeps the duplicate
