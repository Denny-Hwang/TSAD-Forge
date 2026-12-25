"""gesdd가 수렴하지 않는 입력에서도 PCA 계열이 점수를 낸다 (v0.4 full 실행의 실패 2건)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tsad_forge.models._linalg import economy_svd
from tsad_forge.models.registry import get_model

MODELS = ["sub_pca", "pca_t2spe", "ensemble_simple"]


@pytest.fixture
def series() -> tuple[np.ndarray, np.ndarray]:
    """실패한 시리즈처럼 상수 채널이 섞여 윈도우 행렬의 랭크가 모자란 다변량 데이터."""
    rng = np.random.default_rng(0)
    t = np.arange(900)
    base = np.stack([np.sin(2 * np.pi * t / p) for p in (40, 55, 70)], axis=1)
    X = np.concatenate([base + 0.05 * rng.normal(size=base.shape), np.zeros((900, 2))], axis=1)
    X[700:720, 0] += 3.0
    return X[:500], X[500:]


def _no_convergence(*args, **kwargs):
    raise np.linalg.LinAlgError("SVD did not converge")


def _scores(name: str, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    return get_model(name, seed=0).fit(train).score(test)


@pytest.mark.parametrize("name", MODELS)
def test_scores_survive_a_gesdd_failure(name, series, monkeypatch):
    expected = _scores(name, *series)
    monkeypatch.setattr(np.linalg, "svd", _no_convergence)
    with pytest.warns(RuntimeWarning, match="retrying with gesvd"):
        got = _scores(name, *series)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


def test_result_is_numpys_own_when_it_converges(series):
    Z = series[0] - series[0].mean(axis=0)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_S, got_Vt = economy_svd(Z)
    np.testing.assert_array_equal(got_S, S)
    np.testing.assert_array_equal(got_Vt, Vt)


def test_non_finite_input_still_fails(series, monkeypatch):
    monkeypatch.setattr(np.linalg, "svd", _no_convergence)
    Z = series[0].copy()
    Z[3, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        economy_svd(Z)
