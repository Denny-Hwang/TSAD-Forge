# 순위는 평가 선택에 얼마나 달려 있는가 {#rank-sensitivity}

**상위권에서 평가를 바꿔도 유지되는 자리는 `sub_knn`의 1위뿐이다.** 2위부터는 점수를 어떻게 정렬하는지,
데이터셋을 어떻게 평균하는지, 라벨이 어디에 있는지에 따라 순서가 바뀐다. Gen 0–2 탐지기 21개를 평가 조건
3,360개로 다시 순위 매겼다. 탐지기는 다시 실행하지 않았다.

지표: VUS-PR. 데이터: 주 리더보드의 시리즈 457개(원천 데이터셋 9개, TSB-AD 사본을 남기면 853개).
시드: 1개, `iforest`만 3개. 기준 조건: [v0.4 리더보드](leaderboard/full.md).

![평가 조건 3,360개에서 탐지기별 순위 범위](assets/rank_sensitivity_ranges.svg)

*막대는 가운데 90% 범위, 점은 v0.4 리더보드 순위, 고리는 중앙값이다.*

조건을 잘 고르면 21개 중 11개가 3위 안에 든다. 논쟁의 여지가 큰 선택을 뺀 좁은 조건 576개에서도 8개가
가능하다.

## 유지되는 결론과 뒤집히는 결론

결론이 성립한 조건의 비율:

| 결론 | 전체 3,360 | 좁은 576 | 판정 |
|---|---:|---:|---|
| `sub_knn`이 `matrix_profile`보다 높다 | 100% | 100% | 유지 |
| `hbos`가 `iforest`보다 높다 | 100% | 100% | 유지 |
| `sub_knn`이 1위다 | 99.9% | 100% | 유지 |
| 모든 탐지기가 무작위 점수(`dummy`)보다 높다 | 98.8% | 100% | 유지 |
| `iforest`는 10위 밖이다 | 97.5% | 99.8% | 유지 |
| 하위 4개는 `online_cusum`, `online_ewma`, `spectral_residual`, `dummy`다 | 73.0% | 91.0% | 대체로 유지 |
| `sub_pca`가 `ewma`보다 높다 | 67.6% | 82.6% | 조건에 따라 다름 |
| `sub_pca`가 3위 안이다 | 52.0% | 55.6% | 조건에 따라 다름 |
| `ewma`가 `matrix_profile`보다 높다 | 51.7% | 44.8% | 뒤집힘 |
| `ewma`가 `lof`보다 높다 | 46.1% | 28.2% | 뒤집힘 |
| `matrix_profile`은 10위 밖이다 | 37.9% | 34.5% | 뒤집힘 |
| `ewma`가 3위 안이다 | 33.6% | 19.3% | 뒤집힘 |
| 3위 안은 `sub_knn`, `sub_pca`, `ewma`다 | 15.7% | 9.4% | 뒤집힘 |

통계적으로 뚜렷한 차이와 유지되는 결론은 다르다. 기준 조건에서 시리즈 bootstrap으로 차이가 뚜렷한 쌍은
210개 중 177개다. 이 중 66개는 전체 조건의 95%에 못 미치는 조건에서만 순서를 지켰고, 좁은 조건에서도
56개가 그랬다.

## 가장 크게 작용하는 선택

![선택 하나를 바꿀 때 순서가 바뀌는 탐지기 쌍의 비율](assets/rank_sensitivity_choices.svg)

*위에서부터 집계, 라벨 이동, TSB-AD 사본, 점수 정렬, 우연 보정, 버퍼 폭, UCR 변형이다. 점선은 기준 조건에서
시리즈(2.7%)와 원천 데이터셋(10.4%)을 다시 뽑은 값이다.*

집계, 라벨 이동, TSB-AD 사본, 점수 정렬은 각각 원천 안에서 시리즈를 다시 뽑을 때(2.7%)보다 두 배 넘게 많은
쌍을 뒤집는다. 원천 데이터셋 9개를 다시 뽑으면 10.4%가 뒤집히므로, 원천이 9개뿐이라는 점도 그만큼 큰
불확실성이다. 모든 선택을 함께 바꾸면 기준 순서와 평균 15.7%의 쌍이 다르다(Kendall τ 0.69).

## 하나만 바꿨을 때

기준: `center` 정렬, 시리즈별 자동 버퍼, 우연 보정 없음, 원천 단위 macro 평균, UCR 변형 묶음, TSB-AD 사본
제거, 원래 라벨.

| 바꾼 선택 | 3위까지 | 뒤집힌 쌍 (210개 중) | 가장 크게 움직인 탐지기 |
|---|---|---:|---|
| 없음 (기준) | sub_knn, sub_pca, ewma | – | – |
| 정렬: end | sub_knn, ewma, knn | 5 | sub_pca 2 → 6 |
| 정렬: max | sub_knn, sub_pca, lof | 14 | matrix_profile 17 → 12 |
| 버퍼: 없음 | sub_knn, sub_pca, knn | 16 | ensemble_simple 11 → 7 |
| 버퍼: 자동 폭의 절반 | sub_knn, sub_pca, knn | 7 | cusum 14 → 16 |
| 버퍼: 자동 폭의 2배 | sub_knn, sub_pca, ewma | 1 | cusum 14 → 13 |
| 버퍼: 고정 100 | sub_knn, sub_pca, knn | 9 | cusum 14 → 16 |
| 우연 보정 | sub_knn, sub_pca, knn | 20 | ensemble_simple 11 → 4 |
| 시리즈가 하나뿐인 PSM, MBA를 뺀 macro | sub_knn, ewma, sub_pca | 9 | cusum 14 → 12 |
| pooled 평균 | sub_knn, sub_pca, lof | 28 | matrix_profile 17 → 5 |
| 평균 순위 | sub_knn, lof, sub_pca | 41 | matrix_profile 17 → 6 |
| UCR 변형을 따로 셈 | sub_knn, sub_pca, ewma | 0 | – |
| TSB-AD 사본을 남김 | sub_knn, sub_pca, stl_residual | 17 | stl_residual 9 → 3 |
| 라벨 ±25 이동 (3회 추첨) | sub_knn, sub_pca, ewma | 3 | cusum 14 → 13 |
| 라벨 ±100 이동 (3회 추첨) | 1위만 같음 | 21–28 | cusum 14 → 2 (3회 중 1회) |

원천 두 개가 이 변화의 상당 부분을 설명한다.

- **UCR과 `matrix_profile`.** `matrix_profile`은 UCR과 MGAB에서만 강하다. UCR의 비중이 작은 macro에서는
  17위, 비중이 큰 pooled에서는 5위다. UCR 안에서도 `center` 정렬일 때만 `sub_knn`을 앞선다(0.276 대 0.266).
  `end`에서는 0.183 대 0.215, `max`에서는 0.321 대 0.365로 뒤진다.
- **SKAB과 `ewma`.** SKAB을 빼면 `ewma`는 3위에서 8위, `lof`는 7위에서 11위로 내려간다(Kendall τ 0.76).
  다른 원천은 하나씩 빼도 τ가 0.91 이상이다.

## 리더보드를 읽는 법

1. 순위는 범위와 함께 인용한다: `ewma`는 3위이고 90% 범위는 2~11위다.
2. "`sub_knn`이 1위이고, 그다음 순서는 평가에 달려 있다"는 근거가 있다. "`matrix_profile`은 가장 약한 축에
   든다"는 근거가 없다.
3. 집계의 영향이 가장 크므로 macro, pooled, 평균 순위의 순서를 나란히 보인다.

## 방법

`scripts/score_multiverse.py`가 저장된 원시 점수를 조건마다 다시 채점하고, `scripts/rank_sensitivity.py`가
순위를 매기고 그림을 그린다.

| 선택 | 값 | 좁은 조건 |
|---|---|---|
| 점수 정렬 | end, center, max | 모두 |
| VUS 버퍼의 최대 폭 | 0, 절반, 자동, 2배, 고정 100 | 0 제외 |
| 우연 보정 | 없음, (점수 − 우연) / (1 − 우연) | 모두 |
| 집계 | macro, PSM·MBA를 뺀 macro, pooled, 평균 순위 | 두 번째 제외 |
| UCR 변형 | 묶음, 따로 | 모두 |
| TSB-AD 사본 | 제거, 유지 | 제거만 |
| 라벨 | 원래, 이벤트마다 ±25 또는 ±100 샘플 이동(각 3회 추첨) | ±100 제외 |

- **비중.** 선택마다 각 값의 비중이 같다. 라벨 이동의 세 추첨은 한 값의 비중을 나눠 가진다.
- **뒤집힌 비율.** 선택 하나만 바꿀 때 순서가 바뀌는 탐지기 쌍의 비율을 나머지 선택의 모든 조합에서 평균했다.
- **뺀 시리즈.** SMD의 TSB-AD 사본 하나(`076_SMD_id_20`)는 이 연구를 할 때 `sub_pca`가 실패한 상태여서 모든 탐지기에서 뺐다. 사본을
  남긴 조건에만 영향이 있다.
- **다시 뽑기.** 탐지기 쌍은 bootstrap 2,000회, 뒤집힌 비율은 1,000회다.
- **확인.** 저장된 VUS-PR 19,640개를 모두 다시 계산했고 가장 큰 차이가 1e-15보다 작았다. 빠른 VUS는 표본
  시리즈와 테스트에서 라이브러리의 VUS와 같다.

```bash
python scripts/score_multiverse.py --results-dir benchmarks/results_full_v04 --out benchmarks/results_multiverse
python scripts/rank_sensitivity.py --scores benchmarks/results_multiverse \
    --specs benchmarks/rank_sensitivity_specs.parquet --figures docs/assets
```

이 페이지의 수치는 210개 쌍 전체를 포함해 `benchmarks/rank_sensitivity.json`에 있고, 조건 3,360개 각각의
순위는 `benchmarks/rank_sensitivity_specs.parquet`에 있다. v0.4 원시 점수는 아직 게시하지 않았다. 게시된 v0.3
점수도 같은 방법으로 채점할 수 있지만, 최댓값을 취한 뒤 저장된 `matrix_profile`은 두 정렬이 빠진다.

## `ensemble_simple`의 동점 규칙 {#ensemble-ties}

이 연구에서 `ensemble_simple`의 점수가 컴퓨터마다 다르다는 것을 찾았다. 이 모델은 멤버 네 개의 점수를 순위로
바꾸는데, 동점의 순서를 기본 정렬이 안정적이지 않은 `numpy.argsort`에 맡겼다. 저장된 점수를 리눅스에서 다시
만들자 457개 시리즈 중 30개에서 VUS-PR이 0.001 넘게 달랐고, SMAP 채널 하나는 0.41까지 달랐다.

모델 버전 2는 동점에 평균 순위를 준다. 같은 멤버 점수로 macro VUS-PR은 0.352에서 0.353이 되고 순위는 11위로
같다. 457개 중 36개가 0.001 넘게, 최대 0.29 바뀐다. 게시된 리더보드와 이 페이지는 아직 버전 1을 쓴다.

## 한계

- **비율은 확률이 아니다.** 고른 조건과 비중에 따라 달라지므로 좁은 조건도 함께 실었다. 조건 목록은 우리가
  정한 것이고, 선행 논문의 관행을 조사해 정한 것이 아니다.
- **고전 탐지기만 다룬다.** Gen 3–5는 v0.4 결과가 없다.
- **평균 정렬이 빠졌다.** 점을 덮는 모든 윈도우를 평균하는 방식은 선행 벤치마크에서 흔하다. 게시된 v0.3 점수로
  재면 macro VUS-PR이 `sub_knn` 0.472, `sub_pca` 0.427이다. `matrix_profile`은 재지 않았다.
- **라벨 이동은 가정이다.** ±100 샘플은 이벤트가 짧은 시리즈에 지나치게 클 수 있다. 실제 라벨 오차는 재지
  않았다.
- **시리즈가 하나뿐인 원천이 둘이다.** PSM과 MBA는 bootstrap에서 흔들리지 않으므로 뚜렷한 쌍 177개는 실제보다
  많을 가능성이 크다.
- **하이퍼파라미터는 기본값이다.** 튜닝이 순위에 주는 영향은 재지 않았다.

## 관련 연구

시계열에만 있는 선택(정렬, 버퍼, 라벨 이동, 사본)을 함께 조합해 순위 결론을 검증한 연구는 찾지 못했다. 정식
문헌 조사는 아니다.

| 연구 | 한 일 | 남은 부분 |
|---|---|---|
| [Why Ranking Anomaly Detection Algorithms Isn't as Reliable](https://arxiv.org/abs/2608.04613) | 데이터셋, 지표, 하이퍼파라미터, 시드가 순위를 흔드는 정도 | 시계열 고유의 선택 |
| [MIRTO](https://arxiv.org/abs/2610.02136) | 뇌 MRI에서 평가 조건 15,552개의 뒤집힘 비율 | 같은 틀을 시계열에 적용 |
| [Disjoint or Overlapping?](https://arxiv.org/abs/2606.09874) | 윈도우 겹침이 재구성 모델의 순위를 바꿈 | end, center, max 정렬과 VUS-PR |
| [AutoVUS](https://arxiv.org/abs/2611.30385) | 버퍼가 우연 점수를 키우는 문제와 보정 | 보정이 결론에 주는 영향 |
| [VUS (VLDB Journal 2025)](https://www.paparrizos.org/papers/BoniolVLDBJ25.pdf) | 시간 지연에 대한 지표의 견고성 | 순위 결론의 견고성 |
| [Multiple Comparison Matrix](https://arxiv.org/abs/2305.11921) | 평균 순위가 비교 대상에 따라 바뀜 | 원천과 집계의 영향 |
