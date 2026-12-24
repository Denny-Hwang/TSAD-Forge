# v0.4 full CPU 재실행 — 결과 전달 (PR 15 갱신용)

- 실행 장비: Mac mini (Apple Silicon, 10코어, 16 GB), CPU 전용, torch 미설치 가상환경
- 실행 코드: `origin/v0.4-evaluation` @ 216f98b (실행 중 코드 변경 없음, 모든 run `git_dirty: false`)
- 프로토콜: v0.4 기본값 (`score_alignment: center`, conformal 임계값 α=0.01)
- 범위: `configs/full.yaml`, Gen 0–2 CPU 탐지기 21개 (`--models` 필터), `--timeout 7200`
- 결과 폴더: `benchmarks/results_full_v04` (기존 `results_full`과 분리)

## 실행 수

| 단계 | 기간 (PST) | `--jobs` | 계획 | done | failed | timeout | no_data |
|---|---|---:|---:|---:|---:|---:|---:|
| 1. TSB-AD-M 제외 | 12-23 22:25 → 12-24 05:36 | 4 | 30,705 | 30,659 | 0 | 0 | 46 (SWaT, WADI × 23) |
| 2. TSB-AD-M | 12-24 05:36 → 12:56 | 2 | 4,600 | 4,598 | 2 | 0 | 0 |
| 합계 | 14시간 31분 | | 35,305 | 35,257 | 2 | 0 | 46 |

- SWaT/WADI는 신청이 필요한 데이터라 내려받지 않았다 → `no_data`.
- 실패 2건은 같은 스크립트로 한 번 이어서 돌렸고, 다시 같은 이유로 실패했다 (결정적).

### 실패 2건

| run | 오류 |
|---|---|
| `sub_pca` × `tsb_ad_m/076_SMD_id_20_Facility_tr_5925_1st_17580.csv` seed 0 | `numpy.linalg.LinAlgError: SVD did not converge` (`pca.py` fit) |
| `ensemble_simple` × 같은 시리즈 seed 0 | 같음 (내부 sub_pca) |

v0.3 실행(`results_full`)에서는 같은 시리즈의 `sub_pca`가 성공했다. numpy 2.4.6 / scikit-learn 1.9.1.

**`failures.jsonl`은 이 전달에서 뺐다.** traceback에 실행 장비의 절대 경로(사용자 이름 포함)가 들어 있어서다. 실패 기록은 위 표의 2건이 전부다. 전체 run id는 다음과 같다.

- `sub_pca__tsb_ad_m__076_SMD_id_20_Facility_tr_5925_1st_17580.csv__seed0__dfcbe8d6cdea` — `numpy.linalg.LinAlgError: SVD did not converge`
- `ensemble_simple__tsb_ad_m__076_SMD_id_20_Facility_tr_5925_1st_17580.csv__seed0__a6b2c5da8933` — `numpy.linalg.LinAlgError: SVD did not converge`

`MANIFEST.json`은 스냅샷 원본 그대로라 `files`에 `failures.jsonl`이 남아 있고 `counts.failures`도 2다. 따라서 `runs.jsonl.gz`를 `runs.jsonl`로 푼 뒤 `tsad-forge results verify`를 돌리면 `missing: failures.jsonl` 한 줄만 나온다 (확인함). `results.parquet`, `runs.jsonl`의 해시는 일치한다. 풀지 않고 돌리면 `missing: runs.jsonl`도 함께 나온다.

## 스냅샷 (`--license-gate`, 원본 점수 없음)

- `tsad-forge results pack --results-dir benchmarks/results_full_v04 --name results-full-cpu-v04 --license-gate`
- `tsad-forge results verify` → `OK`
- runs 19,778 · metric rows 334,570 · 모델 21 · 데이터셋 11 · failures 2 (`failures.jsonl`은 전달에서 뺌, 위 참고) · scores 0
- 라이선스 확인 TSB 원천: mgab, msl, nab, psm, smap, smd, ucr. 이 밖의 원천 run은 runs.jsonl·results.parquet에 0건 (확인함).
- 공개 스냅샷 `results-full-cpu-20261124`의 19,780 run과의 차이 2는 위 실패 2건이다.
- `runs.jsonl.gz`는 스냅샷의 `runs.jsonl`을 `gzip -9 -n`으로 압축한 것이다. MANIFEST의 sha256 (`1d1d83b6…`)은 압축 전 파일 기준이며, 압축을 풀면 일치한다.

## 테스트 (`origin/v0.4-evaluation` @ 3c49d80로 fast-forward 후)

- `ruff check .` → All checks passed
- `black --check .` → 131 files would be left unchanged
- `pytest` (전체, `TSAD_FORGE_DATA` 지정) → 417 passed, 3 failed, 5 skipped

pytest·ruff·black은 실행용 가상환경에 없어서(새 패키지 설치 금지), 이미 있던 원 저장소 환경의 도구로 돌렸다. 그 환경에는 torch 2.15가 있어 torch 테스트도 실행됐다. numpy·scikit-learn 버전은 실행용 환경과 같고, 불러온 `tsad_forge`는 v0.4 작업 트리의 코드임을 확인했다.

### 실패 3건

`tests/test_training_loop.py::test_default_options_reproduce_legacy_loop[ae|usad|anomaly_transformer]` — 새 학습 루프 점수가 테스트 안의 legacy 루프 점수보다 약 7샘플(window 16의 절반) 앞서 바뀐다. legacy 루프는 창 점수를 오른쪽 끝 정렬(`len(Xt) - len(ws) + 1`)로 펼치므로, v0.4의 center 정렬이 테스트에 반영되지 않은 것으로 보인다 (추정, 코드 미수정). CI의 torch job은 `test_gen34_models.py`, `test_gen5_models.py`, `test_timesfm.py`만 돌리고 메인 job에는 torch가 없어서, 이 테스트는 CI에서 실행되지 않는다. 테스트는 고치거나 끄지 않았다.

### 건너뛴 5건

`tests/test_downloads.py`의 4건(smd, nab, psm, skab)과 checksum 1건. 이 테스트는 `TSAD_FORGE_DATA`가 아니라 저장소 안의 `data/`를 직접 보는데, v0.4 작업 트리에는 `data/`가 없다 (데이터는 원 저장소 폴더에 있고 복사하지 않았다).

### 테스트 끝부분

```
=========================== short test summary info ============================
FAILED tests/test_training_loop.py::test_default_options_reproduce_legacy_loop[ae]
FAILED tests/test_training_loop.py::test_default_options_reproduce_legacy_loop[usad]
FAILED tests/test_training_loop.py::test_default_options_reproduce_legacy_loop[anomaly_transformer]
SKIPPED [1] tests/test_downloads.py:24: smd data not present and TSAD_FORGE_NETWORK_TESTS != 1
SKIPPED [1] tests/test_downloads.py:24: nab data not present and TSAD_FORGE_NETWORK_TESTS != 1
SKIPPED [1] tests/test_downloads.py:24: psm data not present and TSAD_FORGE_NETWORK_TESTS != 1
SKIPPED [1] tests/test_downloads.py:24: skab data not present and TSAD_FORGE_NETWORK_TESTS != 1
SKIPPED [1] tests/test_downloads.py:75: psm not downloaded
```

## 중복 검사 (`scripts/check_dataset_overlap.py` @ main 8ede1f0, 전체 로컬 데이터)

결과: `transfer/dataset_overlap.json` (기존 `benchmarks/dataset_overlap.json`은 그대로). 중복 397 · unresolved 0.

1. **건너뛴 데이터**: `skip` 83줄, 모두 SMAP/MSL. 스크립트는 채널 파일 82개를 SMAP·MSL 로더에 모두 넣고, 다른 우주선 쪽은 로더가 `KeyError`로 거부한다 (설계대로, 81줄). 실제로 빠진 것은 **T-10** 하나다. 파일은 있지만 `labeled_anomalies.csv`에 행이 없어 어느 쪽으로도 로드되지 않는다. TSB-AD의 SMAP/MSL 시리즈는 모두 짝을 찾았다 (SMAP 46/46, MSL 25/25).
2. **기존 369쌍**: 모두 남았다 (누락 0). 상대가 바뀐 쌍은 47개다.
   - MSL/SMAP 다변량 10개: C-2 → T-12, D-14, T-4, M-7, T-5, M-5, T-9, M-6 (8개), P-10 → P-14, A-1 → E-9. 보고서가 말한 "52개 중 10개의 잘못된 상대"와 수가 맞는다.
   - 단변량 MSL 2개: `140_MSL_id_1` C-2 → T-12, `142_MSL_id_3` P-10 → P-14.
   - UCR 35개: 같은 원 시계열에서 나온 UCR 변형들 사이에서 상대가 다른 번호로 바뀌었다 (예: 121 → 122/124/125/126). 중복 여부는 그대로다.
3. **새 쌍 28개와 보고서(`reports/frozen_stretches_20261224.md`)의 27개**: 27개 모두 새 결과에 같은 상대로 나온다.
   - 근거가 약했던 3개도 모두 확인됐다.
     - `tsb_ad_m/170_SMAP_id_27` → `smap/A-1`: 25열 모두 같음, 값 변화 1,397, 라벨 일치 1.0
     - `tsb_ad_u/144_MSL_id_5` → `msl/P-10`: 값 변화 394, 라벨 일치 1.0
     - `tsb_ad_m/115_PSM_id_1` → `psm/all`: test 구간 기준, 25열, 값 변화 87,840, 라벨 일치 1.0
   - 보고서에 없던 1개: `tsb_ad_m/159_SMAP_id_16` → `smap/G-7` (25열 모두 같음, 값 변화 93, 라벨 일치 1.0).
   - 참고: `tsb_ad_u/531_SMAP_id_1` (R-1), `534_SMAP_id_4` (D-8)는 값 변화가 2회뿐이다 (`MIN_CHANGES` 32 미만). 라벨 일치 1.0이라 `pairs`로 분류됐다.
4. **unresolved**: 0건.
