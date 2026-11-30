"""Benchmark profiles: mini is tiny and runnable, open never needs an access-restricted dataset."""

from pathlib import Path

from tsad_forge.models.registry import list_models
from tsad_forge.runner.matrix import load_profile

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RESTRICTED = {"swat", "wadi", "yahoo_s5"}


def _data_names(profile):
    out = []
    for d in profile["datasets"]:
        out.append(d if isinstance(d, str) else d["data"])
    return out


def test_open_profile_excludes_restricted_datasets_and_keeps_full_models():
    full, opn = load_profile(CONFIGS / "full.yaml"), load_profile(CONFIGS / "open.yaml")
    assert not RESTRICTED & set(_data_names(opn))
    assert opn["models"] == full["models"]  # inherited: same detectors as full
    assert opn["defaults"] == full["defaults"]
    assert opn["results_dir"] != full["results_dir"]
    assert len(_data_names(opn)) < len(_data_names(full))


def test_mini_profile_is_small_and_uses_registered_models():
    mini = load_profile(CONFIGS / "mini.yaml")
    names = [m if isinstance(m, str) else m["model"] for m in mini["models"]]
    assert len(names) <= 6 and len(mini["datasets"]) <= 4
    assert set(names) <= set(list_models())
    assert {"synthetic"} & set(_data_names(mini))  # runs everywhere without a download
