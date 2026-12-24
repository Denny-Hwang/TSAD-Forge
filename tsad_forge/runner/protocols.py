"""평가 프로토콜 — 순위와 임계값 지표를 바꾸는 기본값을 한 곳에서 관리한다.

프로토콜은 config 기본값의 묶음이다. `DEFAULT_CONFIG`가 `DEFAULT_PROTOCOL`을 펼쳐 쓰고,
프로파일의 `protocol:` 키나 `--protocol` 플래그로 바꿀 수 있다. 결과에는 이름이 아니라
펼쳐진 값이 기록되므로 config_hash의 의미는 그대로다.

- ``v0.4`` (기본): 모든 윈도우 탐지기가 같은 점수 정렬(center)을 쓰고, 임계값은 train 점수로
  보정한 conformal(alpha=0.01)이다.
- ``v0.3``: 공개 스냅샷 ``results-full-cpu-20261124``와 커밋된 lite 결과의 설정. 정렬은
  탐지기마다 다르고(대부분 end, matrix_profile만 max), 임계값은 test 점수의 0.99 분위수다.
"""

from __future__ import annotations

import copy

PROTOCOLS: dict[str, dict] = {
    "v0.3": {
        "score_alignment": "native",
        "threshold": {"method": "quantile", "q": 0.99},
    },
    "v0.4": {
        "score_alignment": "center",
        "threshold": {"method": "conformal", "alpha": 0.01},
    },
}

DEFAULT_PROTOCOL = "v0.4"


def protocol_defaults(name: str = DEFAULT_PROTOCOL) -> dict:
    """프로토콜 이름 -> config 기본값 (호출자가 수정해도 원본은 그대로)."""
    if name not in PROTOCOLS:
        raise KeyError(f"unknown protocol '{name}'. Available: {sorted(PROTOCOLS)}")
    return copy.deepcopy(PROTOCOLS[name])
