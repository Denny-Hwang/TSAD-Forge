"""슬라이딩 윈도우 임베딩 유틸 — subsequence 기반 탐지기 공용.

윈도우 점수를 point 점수로 되돌리는 규칙(score alignment)은 지표를 크게 바꾼다. 그래서
탐지기마다 따로 정하지 않고 여기 한 곳에서 정의하며, 모든 윈도우 탐지기가 같은 기본값
(`DEFAULT_ALIGNMENT`)을 쓴다.

- ``end``: 윈도우의 마지막 지점에 할당. 미래를 보지 않으므로 온라인 운영에 맞다.
- ``center``: 윈도우의 가운데 지점에 할당. TSB-AD의 PCA/KNN/IForest/HBOS 패딩과 같다.
- ``max``: 각 지점을 덮는 모든 윈도우 점수의 최댓값.

``center``와 ``max``는 각각 약 window/2, window-1 지점의 미래 값을 쓰는 사후(offline) 규칙이다.
"""

from __future__ import annotations

import math

import numpy as np

ALIGNMENTS = ("end", "center", "max")

#: v0.4 공통 기본값. TSB-AD(참조 프로토콜)와 같은 가운데 정렬.
DEFAULT_ALIGNMENT = "center"

#: config에서 "이 모델의 v0.3 동작"을 뜻하는 값 (BaseDetector.native_alignment로 해석된다).
NATIVE_ALIGNMENT = "native"


def embed_windows(X: np.ndarray, window: int) -> np.ndarray:
    """[T, D] -> [T-window+1, window*D] 슬라이딩 윈도우 평탄화."""
    T, D = X.shape
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if T < window:
        raise ValueError(f"series length {T} < window {window}")
    view = np.lib.stride_tricks.sliding_window_view(X, window, axis=0)  # [T-w+1, D, w]
    return view.transpose(0, 2, 1).reshape(T - window + 1, window * D)


def window_scores_to_points(
    window_scores: np.ndarray, T: int, window: int, align: str = "end"
) -> np.ndarray:
    """[T-window+1] 윈도우 점수 -> [T] point 점수.

    ``end``/``center``에서 할당되지 않는 양끝 지점은 가장 가까운 윈도우 점수로 채운다.
    탐지기는 항상 ``align=self.score_alignment``를 넘겨야 한다 (기본값은 저수준 호출용).
    """
    ws = np.asarray(window_scores, dtype=np.float64)
    n = T - window + 1
    if len(ws) != n:
        raise ValueError(f"expected {n} window scores for T={T}, window={window}, got {len(ws)}")
    if align == "max":
        pad = np.full(window - 1, -np.inf)
        # NaN은 최댓값에서도 전파된다 -> 붕괴한 모델이 check_scores에 그대로 걸린다
        padded = np.concatenate([pad, ws, pad])
        return np.lib.stride_tricks.sliding_window_view(padded, window).max(axis=1)
    if align == "end":
        lead = window - 1
    elif align == "center":
        lead = math.ceil((window - 1) / 2)  # TSB-AD 패딩과 동일
    else:
        raise ValueError(f"unknown score alignment '{align}' (expected one of {ALIGNMENTS})")
    scores = np.empty(T, dtype=np.float64)
    scores[lead : lead + n] = ws
    scores[:lead] = ws[0]
    scores[lead + n :] = ws[-1]
    return scores
