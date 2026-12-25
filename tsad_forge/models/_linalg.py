"""선형대수 유틸 — LAPACK 구현 차이로 실행이 깨지지 않게 하는 얇은 층.

``numpy.linalg.svd``는 분할정복 루틴(``gesdd``)을 쓴다. 빠르지만, 입력이 유한하고 멀쩡해도
일부 LAPACK 구현에서 "SVD did not converge"로 끝날 수 있다. 상수 채널이 많은 다변량 시리즈의
윈도우 행렬(열이 통째로 0이라 랭크가 모자란 행렬)에서 macOS 27.2.1의 Accelerate가 실제로
그랬다. QR 반복 루틴(``gesvd``)은 느리지만 다른 알고리즘이라 같은 입력을 풀어낸다.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import linalg as scipy_linalg


def economy_svd(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """축약형 SVD의 (특이값, 오른쪽 특이벡터 Vt).

    항상 ``numpy.linalg.svd``를 먼저 쓰므로, 그것이 수렴하는 입력의 결과는 바뀌지 않는다.
    수렴하지 않을 때만 ``gesvd``로 다시 푼다. 입력에 NaN/inf가 있으면 대체 루틴으로
    가리지 않고 원래 오류를 그대로 낸다.
    """
    try:
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError:
        if not np.isfinite(Z).all():
            raise
        warnings.warn(
            "numpy.linalg.svd (gesdd) did not converge on finite input; retrying with gesvd",
            RuntimeWarning,
            stacklevel=2,
        )
        _, S, Vt = scipy_linalg.svd(Z, full_matrices=False, lapack_driver="gesvd")
    return S, Vt
