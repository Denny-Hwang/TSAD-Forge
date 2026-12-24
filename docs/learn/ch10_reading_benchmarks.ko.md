# ch10 — 벤치마크 읽는 법: 이 저장소 리더보드 해석 가이드

> 대응 노트북: `notebooks/ch10_reading_benchmarks.ipynb`

## 리더보드를 읽는 순서

0. **이 페이지에 무엇이 들어 있는지 먼저 확인한다.** 어떤 프로파일(lite/full)인지, 어떤 세대가
   있는지, 엔티티가 몇 개이고 어느 원천에서 왔는지 — [대표 수치](../headline-numbers.md)를
   보라. full 페이지에는 현재 Gen 0–2만 있어 새 세대에 대해서는 아무것도 말해 주지 않는다.
1. **어떤 순위든 보기 전에 순위 견고성 표부터.** 순위는 집계 방식과 함께일 때만 의미가
   있다: pooled, 원천 데이터셋 macro, 정규화 순위, 데이터셋 하나 빼기, bootstrap 구간.
   순위가 많이 움직이는 모델은 이 데이터로는 순서가 정해지지 않은 것이다. (노트북: 같은
   결과를 세 가지로 순위 매기기.)
2. **Critical Difference 다이어그램**: 평균 순위 차이가 CD보다 작으면 통계적으로
   구분 불가 — "1등"이라는 말에 의미가 없는 구간이다.
3. **성능 vs 비용 산점도**: VUS-PR 0.02 차이를 위해 100배의 실행시간을 지불할
   것인가? 배포 관점의 질문이다.
4. **지표 괴리 차트**: PA-F1과 VUS-PR의 괴리가 큰 모델은 "이벤트를 스치기만 하는"
   모델이다.
5. **실패 양상 차트**: 각 run의 임계값에서 탐지기가 어떤 이상(점 / 짧은 / 긴)을 놓치는지,
   얼마나 늦게 울리는지, 이상이 없는 곳에서 얼마나 자주 경보하는지.
6. **세대별 진화 차트는 마지막에, 단서와 함께.** 모든 세대가 비교 가능한 학습 예산으로
   들어 있을 때만 "세대가 오르면 성능이 오르는가?"에 답한다. 현재 full 실행에서는
   Gen 3–5가 없거나(full) 덜 학습되어(lite DL) 아직 이 질문에 답할 수 없다.

## 이 저장소 결과의 한계 (정직하게)

- full 프로파일은 CPU의 Gen 0–2다. Gen 3–5는 GPU 실행을 기다린다.
- lite 프로파일은 부분집합이고, DL config는 CPU smoke 예산(적은 epoch, 튜닝 없음)이다 —
  그 모델들을 과소평가하며, 반대로 Gen 1–2보다 유리한 튜닝도 하지 않았다.
- **집계 규칙이 순위를 좌우한다.** 주 집계는 시리즈를 한 번씩만 세고 라이선스가 문서화된
  데이터만 쓴다([방법론](../methodology.md#counting-once)).
  TSB-AD는 독립 데이터셋과 겹치고 대부분의 원천은 라이선스가 확인될 때까지 제외되므로, 여기의
  수치는 TSB-AD 논문의 수치와 비교할 수 없다.
- **라벨은 정답이 아니다.** 이벤트 경계를 ±100 샘플 옮기면 중간 순위 탐지기들의 순서가
  바뀐다(UCR 60개 시리즈에서 순위 상관 VUS-PR 0.88, AUC-PR 0.78). 점수는 같은 라벨 아래에서만
  비교하라.
- 합성 데이터 결과는 주입기 설계에 종속된다 — 실데이터 결과와 분리해서 보라.
- PA-F1 기반 선행 논문 수치와 이 리더보드의 수치는 **비교 불가**다 (ch07).

## 재현 커맨드

리더보드 각 행의 `config_hash`는 results JSON(`benchmarks/results/*.json`)의 전체
설정으로 역참조된다. 동일 커밋에서:

```bash
python benchmarks/run_all.py --profile configs/lite.yaml      # Gen0-2
python benchmarks/run_all.py --profile configs/lite_dl.yaml   # Gen3-4
python benchmarks/run_all.py --profile configs/mamba_compare.yaml  # Gen5 비교
python benchmarks/run_all.py --profile configs/lite_dl_gpu.yaml  # Gen3-5, 실제 학습 예산 (GPU)
tsad-forge viz                                                 # 차트 + 리더보드 재생성
```

워크스테이션/서버에서는 full 매트릭스가 로컬에 내려받은 모든 엔티티를 실행한다.
torch를 쓰지 않는 모델은 병렬 워커 프로세스(`--jobs`)로, torch 모델은 GPU를 순차로
공유하며, 모든 실행은 타임아웃과 함께 격리된다. 실패(`timeout`, `oom`,
`score_health`, `crashed`, `error`)는 매트릭스를 멈추지 않고
`<results_dir>/failures/`에 기록된다. 같은 명령을 다시 실행하면 이어서 돈다.

```bash
python benchmarks/run_all.py --profile configs/full.yaml --dry-run   # 계획 + 상태
python benchmarks/run_all.py --profile configs/full.yaml --jobs 6 --timeout 7200
python benchmarks/run_all.py --profile configs/full.yaml --datasets smd --models iforest,lof
```

대용량 결과(`benchmarks/results_*`, HPO trial)는 커밋하지 않는다. 끝난 실행은
체크섬이 붙은 불변 **스냅샷**으로 GitHub Release에 첨부해 배포하고, 누구나 받아서
차트를 재생성할 수 있다:

```bash
tsad-forge results pack --results-dir benchmarks/results_full --name full-cpu-YYYYMMDD --with-scores --license-gate
gh release upload results-full-cpu-YYYYMMDD dist/snapshots/full-cpu-YYYYMMDD/*
tsad-forge results fetch --base-url https://github.com/Denny-Hwang/TSAD-Forge/releases/download/results-full-cpu-20261124 --dest benchmarks/results_full
tsad-forge viz --results-dir benchmarks/results_full
```

`--with-scores`를 주면 원본 스코어를 `scores-000.zip`, `scores-001.zip`, … 으로 나눠 담는다.
GitHub Release 자산은 파일당 2 GiB 미만이어야 해서 한 조각을 최대 1800 MiB로 둔다
(`--part-size-mb`로 바꿀 수 있다). `gh release upload`는 조각을 모두 올리고, `fetch`는 조각을 모두 받아
매니페스트와 대조해 검증한 뒤 하나의 `scores/` 디렉터리로 푼다.

위 규칙을 뒷받침하는 추가 명령:

```bash
python benchmarks/run_all.py --profile configs/mini.yaml          # 파이프라인 전체 30초 smoke
python benchmarks/run_all.py --profile configs/open.yaml --dry-run  # 누구나 받을 수 있는 데이터만
tsad-forge results rescore --results-dir benchmarks/results_full   # 저장된 점수로 저장된 지표가 재현되는가?
python scripts/check_dataset_overlap.py                            # 어떤 TSB-AD 시리즈가 사본인가?
python scripts/label_sensitivity.py --results-dir benchmarks/results_full  # 라벨 이동에 따른 순위
tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json --results-dir benchmarks/results_full
```

## 참고문헌 (전체)

- Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed...*, TKDE 2021 (arXiv:2009.13807)
- Kim et al., *Towards a Rigorous Evaluation of Time-series Anomaly Detection*, AAAI 2022 (arXiv:2109.05257)
- Paparrizos et al., *Volume Under the Surface (VUS)*, VLDB 2022
- Liu & Paparrizos, *The Elephant in the Room (TSB-AD)*, NeurIPS 2024
- Sarfraz et al., *Position: Quo Vadis, Unsupervised Time Series Anomaly Detection?*, ICML 2024
- Tatbul et al., *Precision and Recall for Time Series*, NeurIPS 2018
- Huet et al., *Local Evaluation of Time Series Anomaly Detection Algorithms*, KDD 2022
- Siffer et al., *Anomaly Detection in Streams with Extreme Value Theory*, KDD 2017
- Hundman et al. (Telemanom), KDD 2018 · Su et al. (OmniAnomaly), KDD 2019 ·
  Audibert et al. (USAD), KDD 2020 · Deng & Hooi (GDN), AAAI 2021 ·
  Xu et al. (Anomaly Transformer), ICLR 2022 · Tuli et al. (TranAD), VLDB 2022 ·
  Yang et al. (DCdetector), KDD 2023 · Wu et al. (TimesNet), ICLR 2023 ·
  Chen et al. (MambaTSAD), IEEE SPL 2024 · Goswami et al. (MOMENT), ICML 2024
