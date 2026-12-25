# TSAD-Forge (한국어 요약)

**시계열 이상탐지(TSAD)를 정직하게 벤치마킹합니다.** 세대별 기법을 하나의 평가 프로토콜로 재현하고, 모든 수치를 config에서 다시 만들 수 있게 합니다.

[English README](README.md) · [리더보드](https://denny-hwang.github.io/TSAD-Forge/leaderboard/) · [학습 트랙](https://denny-hwang.github.io/TSAD-Forge/learn/) · [v0.3 결과 스냅샷](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124)

## 현재까지의 결과

평가 프로토콜 v0.4 실행(2026-12-24, **Gen 0–2만**, 탐지기 21개, CPU): 실행 19,780건, 실패 0건(라이선스가 확인되지 않은 TSB-AD 원천은 쓰지 않았습니다). VUS-PR이 정의된 854개 시리즈에서 독립 데이터셋 사본 397개를 뺀 457개(원천 데이터셋 9개, UCR 사본을 묶으면 독립 단위 349개)에서, VUS-PR을 원천 데이터셋 단위로 macro 평균해 정렬했습니다(결정적 모델 시드 1개, IForest 3개).

- **딥러닝·SSM·파운데이션(Gen 3–5)은 구현되어 있지만 full 프로파일 결과가 아직 없습니다**(CUDA 환경 대기). 이 결과로는 "세대가 오르면 성능이 오르는가"에 답할 수 없습니다.
- Sub-KNN(Gen 2, 0.46)이 모든 집계 방식과 데이터셋 하나씩 빼기에서 1위이고, Sub-PCA(Gen 1, 0.41)가 2위입니다. EWMA·KNN·PCA-T²/SPE·Hotelling T²가 bootstrap 순위 구간이 겹치며 뒤따릅니다. 나머지 순위는 집계 방식에 따라 달라지며(예: LOF는 pooled 3위, macro 7위, 무작위 점수로도 얻는 몫을 빼면 11위), [순위 견고성 표](https://denny-hwang.github.io/TSAD-Forge/leaderboard/full/)가 이를 그대로 보여 줍니다.
- 무작위 점수도 0.22를 받습니다. `chance-adj.` 열은 시계열마다 무작위를 0, 완벽을 1로 다시 맞춘 값이며 Sub-KNN은 0.35입니다.
- 평가 방식이 순위를 바꿉니다. 모든 탐지기에 같은 점수 정렬을 쓰니 Matrix Profile이 5위에서 17위로 내려갔습니다. 이전 v0.3 실행에서는 이 탐지기만 다른 규칙을 썼습니다([바뀐 점](docs/headline-numbers.ko.md#from-v03), [방법론](docs/methodology.ko.md#score-alignment)).
- Point Adjustment(PA) F1은 성능을 부풀리므로(Kim et al., AAAI 2022) `--legacy-pa` 플래그로만 계산하고 경고를 붙입니다.

## 빠른 시작

```bash
git clone https://github.com/Denny-Hwang/TSAD-Forge.git && cd TSAD-Forge
pip install -e ".[dev]"
tsad-forge run --model sub_pca --data synthetic
```

내 데이터(CSV/parquet): `tsad-forge run --model iforest --data path/to/your.csv`. 라벨 열이 없으면 점수와 임계값 결과만, 있으면 전체 지표를 냅니다. Apple Silicon 설치는 [문서 홈](docs/index.ko.md)을 보세요.

## 어디서 시작할까

| 대상 | 시작점 |
| :--- | :--- |
| TSAD 입문 | [학습 트랙](docs/learn/index.ko.md): 10개 챕터와 노트북(통계 관리도부터 Mamba·파운데이션 모델, 평가, 임계값까지) |
| 기법 비교 | [리더보드](https://denny-hwang.github.io/TSAD-Forge/leaderboard/), [모델 카탈로그](docs/models.md), [방법론](docs/methodology.ko.md) |
| 내 데이터에 적용 | `tsad-forge run --data your.csv`, [ch09 산업 적용](docs/learn/ch09_industrial.ko.md) |
| 재현·기여 | [v0.3 결과 스냅샷](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124), [CONTRIBUTING](CONTRIBUTING.md) |

## 원칙

평가 방법론 우선(VUS-PR 주지표) · 단순 baseline 존중 · 같은 시리즈는 한 번만 집계 · 라이선스가 확실하지 않은 데이터는 제외 · permissive 라이선스 코드만 vendored · 성능 주장에는 지표·데이터셋·시드 수를 병기("SOTA"는 리더보드 근거 없이 사용 금지). 데이터셋은 저장소에 커밋하지 않고 다운로드 스크립트만 둡니다. 받은 파일의 SHA-256을 기록하고 8개 원천은 고정값과 대조합니다(UCR, SMAP/MSL은 아직 고정값이 없습니다).

## 알려진 한계

Gen 3–5 full 결과 미완. 재구현 모델은 원 논문과 다른 점이 있고 [모델 카탈로그](docs/models.md)에 명시합니다. TSB-AD 중복 수(397)는 값이 정확히 일치한 경우만 센 하한입니다. 라이선스 게이트는 이 저장소에 라이선스가 문서화된 TSB-AD 원천만 남기므로 Yahoo S5, SWaT 등은 확인될 때까지 제외되고, 벤치마크는 TSB-AD 아카이브보다 작습니다. 독립 데이터셋 일부(UCR "free for research", NAB·SKAB 데이터)는 문구가 느슨하지만 위험이 낮다고 검토해 유지하며 THIRD_PARTY_NOTICES에 기록했습니다.

라이선스: Apache-2.0. 인용: [CITATION.cff](CITATION.cff).
