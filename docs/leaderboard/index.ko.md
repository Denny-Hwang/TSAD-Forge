# Leaderboard

주지표는 **VUS-PR** (Paparrizos et al., VLDB 2022)이며, PA-F1은 기본 표시하지 않습니다
(이유: [ch07](../learn/ch07_evaluation.md)). 각 행의 config_hash는
`benchmarks/results/*.json`에서 전체 설정으로 역참조 가능합니다.

- 현재 수치 테이블: **[lite 리더보드](lite.md)** (lite 프로파일, 자동 생성), **[full 리더보드](full.md)** (full 프로파일, Gen0–2 CPU)
- 아래 차트는 `tsad-forge viz`로 results parquet에서 자동 생성됩니다.

!!! warning "Gen3–4 수치는 덜 학습된 DL(under-trained DL)입니다"
    Gen3–4 행과 박스는 `configs/lite_dl.yaml`(CPU 스모크용 학습 예산: 3–5 epoch,
    window 32, 조기 종료·튜닝 없음)의 결과이며, Gen0–2 `configs/lite.yaml`과 같은 21개
    엔티티에서 실행했습니다. 이 모델들의 실제 성능을 과소평가하므로, 여기서 Gen1–2가
    앞선다고 해서 세대에 대한 결론으로 읽으면 **안 됩니다**. 동일 예산 프로파일은
    `configs/lite_dl_gpu.yaml`입니다 ([방법론](../methodology.md)).

## 세대별 성능 진화 — 세대가 오르면 성능이 오르는가?

<iframe src="../../assets/charts/generation_evolution.html" width="100%" height="520" frameborder="0"></iframe>

## 리더보드 테이블 (지표 선택)

<iframe src="../../assets/charts/leaderboard_table.html" width="100%" height="620" frameborder="0"></iframe>

## 모델 × 데이터셋 히트맵 (VUS-PR)

<iframe src="../../assets/charts/heatmap.html" width="100%" height="560" frameborder="0"></iframe>

## Critical Difference 다이어그램

<iframe src="../../assets/charts/critical_difference.html" width="100%" height="560" frameborder="0"></iframe>

## 성능 vs 비용

<iframe src="../../assets/charts/perf_vs_cost.html" width="100%" height="520" frameborder="0"></iframe>

## 지표 간 괴리 — PA 부풀림의 증거

<iframe src="../../assets/charts/metric_divergence.html" width="100%" height="520" frameborder="0"></iframe>

## 사례 뷰어

<iframe src="../../assets/charts/case_viewer.html" width="100%" height="520" frameborder="0"></iframe>

## 데이터셋 통계

<iframe src="../../assets/charts/dataset_cards.html" width="100%" height="520" frameborder="0"></iframe>

---

## Full 벤치마크 — Gen0–2 (CPU)

출처: 2026-12-24 프로토콜 v0.4 실행(커밋 `216f98b`)
— 모델 21개 × 데이터셋 11개, 19,780 runs, 실패 0건. 독립 엔티티 사본 397개를 뺀 457개 시리즈를 평가했으므로 같은 시리즈를 한 번만 센다. 라이선스가 문서화되지 않은 원천의 TSB-AD 시리즈(로컬 실행 667개)는 쓰지 않았다([정의](../headline-numbers.md)). **표와 순위 견고성: [full 리더보드](full.md).**

!!! warning "Gen0–2만 포함 — 세대에 대한 결론이 아닙니다"
    아래 차트에는 Gen3–5(딥러닝, SSM, 파운데이션) 행이 없습니다(GPU 실행 대기). 따라서
    "세대별 성능" 차트는 Gen0–2만 보여 주며, 새 세대가 옛 세대를 이기는지는 답할 수
    없습니다. 풀링 평균은 엔티티가 많은 데이터셋(UCR)이 지배하므로 표의
    dataset-macro 열을 함께 보십시오.

### 세대별 성능 분포

<iframe src="../../assets/charts_full/generation_evolution.html" width="100%" height="520" frameborder="0"></iframe>

### 리더보드 테이블 (지표 선택)

<iframe src="../../assets/charts_full/leaderboard_table.html" width="100%" height="620" frameborder="0"></iframe>

### 모델 × 데이터셋 히트맵 (VUS-PR)

<iframe src="../../assets/charts_full/heatmap.html" width="100%" height="560" frameborder="0"></iframe>

### Critical Difference 다이어그램

<iframe src="../../assets/charts_full/critical_difference.html" width="100%" height="560" frameborder="0"></iframe>

### 성능 vs 비용

<iframe src="../../assets/charts_full/perf_vs_cost.html" width="100%" height="520" frameborder="0"></iframe>

!!! note "아래 차트는 아직 v0.3 실행 결과입니다"
    원본 점수가 있어야 그릴 수 있는데, 원본 점수는 v0.3 스냅샷
    [`results-full-cpu-20261124`](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124)에만 공개되어 있습니다.

### 지표 간 괴리 — PA 부풀림의 증거

<iframe src="../../assets/charts_full/metric_divergence.html" width="100%" height="520" frameborder="0"></iframe>

### 사례 뷰어

<iframe src="../../assets/charts_full/case_viewer.html" width="100%" height="520" frameborder="0"></iframe>

### 데이터셋 통계

<iframe src="../../assets/charts_full/dataset_cards.html" width="100%" height="520" frameborder="0"></iframe>

### 실패 양상

각 run의 임계값 기준으로, 탐지기가 어떤 이상을 놓치는지, 얼마나 늦게 울리는지, 이상이 없는 곳에서 얼마나 자주 경보하는지(시드 0).

<iframe src="../../assets/charts_full/failure_modes.html" width="100%" height="700" frameborder="0"></iframe>
