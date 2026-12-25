# 대표 수치: 정의와 집계 규칙

README와 리더보드 페이지에 나오는 모든 수치는 여기서 정의한다: 무엇을 세고 무엇을 세지
않는지, 기준일, 다시 계산하는 방법. 수치는 **날짜가 있는 스냅샷**이다. 행끼리 더하지 말고
이름을 바꿔 쓰지 말 것.

실행: 평가 프로토콜 v0.4, 2026-12-24, 커밋 `216f98b`, CPU. 시리즈별·탐지기별 VUS-PR은
[`benchmarks/full_v04_vus_pr.csv`](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/benchmarks/full_v04_vus_pr.csv)에
있다. 전체 실행 파일은 아직 스냅샷으로 게시하지 않았다. 이전 실행(프로토콜 v0.3, 2026-11-24)은 스냅샷
[`results-full-cpu-20261124`](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124)에 그대로 있으며, 그 VUS-PR 값은 여기 값과 비교할 수 없다
([점수 정렬](methodology.md#score-alignment)).

| 수치 | 값 | 집계 규칙 | 재계산 |
|---|---:|---|---|
| 등록된 탐지기 | **42**개 이름 | 모델 레지스트리의 이름 수. 변형(`mamba_tsad_faithful`/`fixed`, `timesfm`, `timesfm3`, `timesfm3_ci`, `timesfm3_prob`)과 `dummy` 기준선을 포함한다. 독립된 방법 42개가 아니다. README는 "40+"로 적는다. | `tsad-forge list models` |
| full 실행의 탐지기 | **21**개 | Gen 0–2만(`configs/full.yaml`의 CPU 부분). Gen 3–5는 없다. | `MANIFEST.json` → `counts.models` |
| 데이터셋 로더 | **14**개 | 등록된 실데이터 로더. 이 중 3개(SWaT, WADI, Yahoo S5)는 접근 제한이라 로컬 파일에서만 로드한다. 합성 생성기는 세지 않는다. | `tsad-forge list datasets` |
| full 실행의 데이터셋 | **11**개 | 실행이 1건 이상인 데이터셋: TSB-AD-U, TSB-AD-M, UCR, NAB, SMAP, MSL, SMD, SKAB, MGAB, PSM, MBA. | `MANIFEST.json` → `counts.datasets` |
| 실행(run) | **19,780**건, 실패 0 | 1 run = (탐지기, 엔티티, 시드) 1건. 결정적 탐지기는 시드 0만, IForest는 시드 0–2. 로컬 full 실행은 35,259건이었고, 라이선스가 문서화되지 않은 원천의 15,479건은 쓰지 않는다(라이선스 게이트). 이 중 SMD 머신 하나의 TSB-AD 사본(`076_SMD_id_20`)을 쓴 `sub_pca`와 `ensemble_simple` 2건은 처음에 "SVD did not converge"로 실패했고, 다른 SVD 루틴으로 다시 푸는 수정을 넣어 2026-12-25에 다시 실행했다(실행 기록의 커밋 `5d29ee4`는 벤치마크 커밋 `216f98b`에 그 수정 `1a3c135`만 더한 로컬 커밋이다). 이 시리즈는 순위에서 빼는 사본이라 본 표의 순위와 평균은 바뀌지 않았다. | `MANIFEST.json` → `counts.runs`, `counts.failures` |
| 실행이 있는 엔티티 | **860**개 | 1 엔티티 = 데이터셋의 시리즈·채널 묶음·머신·파일 하나. | `results.parquet`의 (dataset, channel) 고유 쌍 |
| VUS-PR이 정의된 엔티티 | **854**개 | 6개는 test 구간에 이상 샘플이 없어(NAB "이상 없음" 시리즈, 이상이 train에 있는 TSB-AD 시리즈 등) VUS-PR이 정의되지 않으므로 모든 순위에서 제외한다. | 지표 `vus_pr` 행 |
| 제외: 라이선스 게이트 | **667**개 | 로컬 실행에서 VUS-PR이 정의된 1,521개 중, 이 저장소에 라이선스가 문서화되지 않은 원천의 TSB-AD 시리즈(YAHOO 254, WSD 111, Exathlon 59, SVDB 51, OPPORTUNITY 37, GHL 25, MITDB 21, ... SWaT 3). 각 라이선스가 확인될 때까지 제외한다. | `tsad_forge/runner/aggregation.py`의 `LICENSE_VERIFIED_TSB_SOURCES` |
| 제외: 중복 | **397**개 | 남은 TSB-AD 시리즈 중 독립 엔티티와 값이 정확히 같은 것. 같은 시리즈를 한 번만 세고, 공식 분할을 가진 독립 사본을 남긴다. 남은 TSB-AD 시리즈 전부이므로 독립 시리즈만 순위에 든다. 하한(정확 일치만). | [방법론](methodology.md#counting-once), `benchmarks/dataset_overlap.json` |
| **평가 시리즈**(대표 수치) | **457**개 | 854 − 397 (로컬 실행 기준 1,521 − 667 − 397). | `tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json` |
| 독립 단위 | **349**개 | 457개 시리즈에서 같은 기록의 UCR 사본(원본, `DISTORTED`, `NOISE`)을 하나로 평균한 수. UCR 250개는 독립 단위 142개다. v0.4부터 모든 평균, 순위, 구간, 검정에 쓴다. | `tsad_forge/data/ucr_families.json`; `--no-variant-families`는 457개로 센다 |
| 원천 데이터셋 | **9**개 | macro 평균에 쓰는 그룹: UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA. PSM과 MBA는 시리즈가 각각 1개다. | `tsad_forge/runner/aggregation.py` |
| 지표 행 | 334,604 | 1행 = (run, 지표). 실험 수가 아니다. | `MANIFEST.json` → `counts.metric_rows` |
| 학습 트랙 | **10**개 챕터 | `docs/learn/ch01`–`ch10`, 챕터마다 영어·한국어 페이지와 노트북 1개. | `docs/learn/`, `notebooks/` |

## v0.3에서 바뀐 점 {#from-v03}

2026년 12월까지 이 페이지는 중복 369개, 시리즈 485개, 단위 377개로 세었다. 중복 검색이 한 값이 수천 번
반복되는 신호에서 검색을 포기했기 때문이다. 고친 뒤 전체 데이터로 다시 실행하니 369쌍은 모두 남고 28쌍이
더 나왔다: [멈춘 구간 보고서](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/reports/frozen_stretches_20261224.md)가
의심한 27개와 SMAP 채널 하나다. 369쌍 중 47쌍은 짝이 되는 독립 엔티티가 바뀌었지만 개수에는 영향이 없다.

두 가지가 한꺼번에 순위를 바꾸었으므로 나누어 보인다(dataset-macro VUS-PR, 괄호는 순위):

| | v0.3 실행, 485개 | v0.3 실행, 457개 | v0.4 실행, 485개 | **v0.4 실행, 457개** |
|---|---:|---:|---:|---:|
| `sub_knn` | 0.411 (1) | 0.422 (1) | 0.447 (1) | 0.458 (1) |
| `sub_pca` | 0.363 (3) | 0.373 (6) | 0.398 (2) | 0.408 (2) |
| `ewma` | 0.374 (2) | 0.385 (2) | 0.374 (3) | 0.385 (3) |
| `knn` | 0.361 (4) | 0.384 (3) | 0.361 (4) | 0.384 (4) |
| `pca_t2spe` | 0.356 (6) | 0.380 (4) | 0.356 (5) | 0.380 (5) |
| `hotelling_t2` | 0.355 (7) | 0.377 (5) | 0.355 (6) | 0.377 (6) |
| `lof` | 0.350 (9) | 0.368 (7) | 0.351 (8) | 0.370 (7) |
| `zscore` | 0.346 (10) | 0.366 (8) | 0.346 (9) | 0.366 (8) |
| `stl_residual` | 0.351 (8) | 0.360 (9) | 0.351 (7) | 0.360 (9) |
| `ocsvm` | 0.335 (11) | 0.350 (11) | 0.338 (10) | 0.353 (10) |
| `ensemble_simple` | 0.320 (12) | 0.338 (12) | 0.333 (11) | 0.352 (11) |
| `hbos` | 0.295 (17) | 0.303 (17) | 0.324 (12) | 0.338 (12) |
| `matrix_profile` | 0.360 (5) | 0.358 (10) | 0.302 (15) | 0.295 (17) |
| `dummy` | 0.213 (21) | 0.223 (21) | 0.213 (21) | 0.223 (21) |

v0.4 프로토콜은 `sub_pca`를 올리고 `matrix_profile`을 내렸으며(모두 같은 점수 정렬), `hbos`를 올렸다(구현
수정). 사본 28개를 빼도 v0.4 실행의 1~6위는 바뀌지 않는다.

## 일부러 대표 수치로 쓰지 않는 것

- **독립 데이터셋 + TSB-AD 엔티티 합계.** 둘을 더하면 같은 시리즈를 두 번 센다(위의 397 참고).
- **TSB-AD 아카이브의 규모.** 대부분이 라이선스 게이트로 제외되므로 이 벤치마크는 TSB-AD 재현이 아니며, TSB-AD 논문의 수치와 비교할 수 없다.
- **새 세대가 옛 세대를 이긴다는 내용.** full 실행에 Gen 3–5 행이 없다.
- **집계 방식 없는 모델별 점수.** 순위는 엔티티를 묶는 방식에 따라 달라진다.
  [순위 견고성 표](leaderboard/full.md)에 그 폭이 있다.
- **1위 다음의 순서.** 평가에 달려 있다: 지금의 상위 3개가 함께 3위 안에 드는 경우는 조건 3,360개 중
  15.7%다([순위 민감도](rank-sensitivity.md)).

## 갱신 절차

새 스냅샷을 게시할 때: 위의 스냅샷 이름과 날짜를 고치고, 리더보드를 다시 만들고
(`tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json`), 데이터셋이
바뀌었으면 `scripts/check_dataset_overlap.py`를 다시 실행하고, README 그림
(`scripts/make_readme_figure.py`)을 다시 만든다.
