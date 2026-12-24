# 대표 수치: 정의와 집계 규칙

README와 리더보드 페이지에 나오는 모든 수치는 여기서 정의한다: 무엇을 세고 무엇을 세지
않는지, 기준일, 다시 계산하는 방법. 수치는 **날짜가 있는 스냅샷**이다. 행끼리 더하지 말고
이름을 바꿔 쓰지 말 것.

스냅샷: `results-full-cpu-20261124` (결과 일자 2026-11-24, 커밋 `112d4d6`, `725bbd6`).
매니페스트: [릴리스 페이지](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124).

| 수치 | 값 | 집계 규칙 | 재계산 |
|---|---:|---|---|
| 등록된 탐지기 | **42**개 이름 | 모델 레지스트리의 이름 수. 변형(`mamba_tsad_faithful`/`fixed`, `timesfm`, `timesfm3`, `timesfm3_ci`, `timesfm3_prob`)과 `dummy` 기준선을 포함한다. 독립된 방법 42개가 아니다. README는 "40+"로 적는다. | `tsad-forge list models` |
| 스냅샷의 탐지기 | **21**개 | Gen 0–2만(`configs/full.yaml`의 CPU 부분). Gen 3–5는 없다. | `MANIFEST.json` → `counts.models` |
| 데이터셋 로더 | **14**개 | 등록된 실데이터 로더. 이 중 3개(SWaT, WADI, Yahoo S5)는 접근 제한이라 로컬 파일에서만 로드한다. 합성 생성기는 세지 않는다. | `tsad-forge list datasets` |
| 스냅샷의 데이터셋 | **11**개 | 실행이 1건 이상인 데이터셋: TSB-AD-U, TSB-AD-M, UCR, NAB, SMAP, MSL, SMD, SKAB, MGAB, PSM, MBA. | `MANIFEST.json` → `counts.datasets` |
| 실행(run, 게시본) | **19,780**건, 실패 0 | 1 run = (탐지기, 엔티티, 시드) 1건. 결정적 탐지기는 시드 0만, IForest는 시드 0–2. 로컬 full 실행은 35,259건이었고, 라이선스가 문서화되지 않은 원천의 15,479건은 게시하지 않았다(라이선스 게이트). | `MANIFEST.json` → `counts.runs`, `counts.failures` |
| 실행이 있는 엔티티 | **860**개 | 1 엔티티 = 데이터셋의 시리즈·채널 묶음·머신·파일 하나. | `results.parquet`의 (dataset, channel) 고유 쌍 |
| VUS-PR이 정의된 엔티티 | **854**개 | 6개는 test 구간에 이상 샘플이 없어(NAB "이상 없음" 시리즈, 이상이 train에 있는 TSB-AD 시리즈 등) VUS-PR이 정의되지 않으므로 모든 순위에서 제외한다. | 지표 `vus_pr` 행 |
| 제외: 라이선스 게이트 | **667**개 | 로컬 실행에서 VUS-PR이 정의된 1,521개 중, 이 저장소에 라이선스가 문서화되지 않은 원천의 TSB-AD 시리즈(YAHOO 254, WSD 111, Exathlon 59, SVDB 51, OPPORTUNITY 37, GHL 25, MITDB 21, ... SWaT 3). 각 라이선스가 확인될 때까지 제외하며 게시 스냅샷에 들어 있지 않다. | `tsad_forge/runner/aggregation.py`의 `LICENSE_VERIFIED_TSB_SOURCES` |
| 제외: 중복 | **369**개 | 남은 TSB-AD 시리즈 중 독립 엔티티와 값이 정확히 같은 것. 같은 시리즈를 한 번만 세고, 공식 분할을 가진 독립 사본을 남긴다. 하한(정확 일치만). | [방법론](methodology.md#counting-once), `benchmarks/dataset_overlap.json` |
| **평가 시리즈**(대표 수치) | **485**개 | 854 − 369 (로컬 실행 기준 1,521 − 667 − 369). | `tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json` |
| 독립 단위 | **377**개 | 485개 시리즈에서 같은 기록의 UCR 사본(원본, `DISTORTED`, `NOISE`)을 하나로 평균한 수. UCR 250개는 독립 단위 142개다. v0.4부터 모든 평균, 순위, 구간, 검정에 쓴다. | `tsad_forge/data/ucr_families.json`; `--no-variant-families`는 485개로 센다 |
| 원천 데이터셋 | **9**개 | macro 평균에 쓰는 그룹: UCR, SMD, NAB, SMAP, MSL, MGAB, SKAB, PSM, MBA(남은 TSB-AD 시리즈는 원천 그룹에 합류). PSM과 MBA는 시리즈가 각각 1개다. | `tsad_forge/runner/aggregation.py` |
| 지표 행 | 275,540 | 1행 = (run, 지표). 실험 수가 아니다. | `MANIFEST.json` → `counts.metric_rows` |
| 학습 트랙 | **10**개 챕터 | `docs/learn/ch01`–`ch10`, 챕터마다 영어·한국어 페이지와 노트북 1개. | `docs/learn/`, `notebooks/` |

## 재검토 중: 중복 369개와 시리즈 485개 {#under-review}

485는 **상한**으로 읽는다. 369개를 찾은 중복 검색은 한 값이 수천 번 반복되는 신호에서 검색을
포기했다. 485개에 남아 있는 TSB-AD 시리즈 28개 중 27개가 독립 엔티티의 사본으로 보인다. 9개는 값이
같고, 15개는 길이·라벨·값이 바뀌는 시점이 같으며, 3개는 가능성이 높지만 확인하지 못했다. 검색은
`scripts/check_dataset_overlap.py`에서 고쳤다. 전체 데이터로 다시 실행할 때까지
`benchmarks/dataset_overlap.json`과 이 페이지의 수치는 바꾸지 않는다. 27개가 모두 확인되면 458개가
남는다. macro VUS-PR 1·2위(`sub_knn`, `ewma`)는 그대로이고 3~10위의 순서가 바뀐다
([자세히](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/reports/frozen_stretches_20261224.md)).

## 일부러 대표 수치로 쓰지 않는 것

- **독립 데이터셋 + TSB-AD 엔티티 합계.** 둘을 더하면 같은 시리즈를 두 번 센다(위의 485 참고).
- **TSB-AD 아카이브의 규모.** 대부분이 라이선스 게이트로 제외되므로 이 벤치마크는 TSB-AD 재현이 아니며, TSB-AD 논문의 수치와 비교할 수 없다.
- **새 세대가 옛 세대를 이긴다는 내용.** 스냅샷에 Gen 3–5 행이 없다.
- **집계 방식 없는 모델별 점수.** 순위는 엔티티를 묶는 방식에 따라 달라진다.
  [순위 견고성 표](leaderboard/full.md)에 그 폭이 있다.

## 갱신 절차

새 스냅샷을 게시할 때: 위의 스냅샷 이름과 날짜를 고치고, 리더보드를 다시 만들고
(`tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json`), 데이터셋이
바뀌었으면 `scripts/check_dataset_overlap.py`를 다시 실행하고, README 그림
(`scripts/make_readme_figure.py`)을 다시 만든다.
