# UCR Anomaly Archive (2021)

**어떤 데이터인가?** UCR 그룹이 ECG, 곤충 EPG, 보행, 산업 센서 등에서 손수 선별한 단변량 250개 — 시계열당 확인된 이상 정확히 1개. 구형 벤치마크의 결함을 고치기 위해 설계된 *단변량 discord 발견*의 기준 셋.

- **출처**: Wu & Keogh (TKDE 2021) — https://www.cs.ucr.edu/~eamonn/time_series_data_2018/
- **구성**: 250개 단변량 시계열. 파일명에 train 경계와 이상 구간이 인코딩:
  `NNN_UCR_Anomaly_<name>_<trainEnd>_<anomStart>_<anomEnd>.txt`
- **라이선스**: 연구 목적 자유 이용
- **다운로드**: `tsad-forge download ucr` (zip 약 250MB)
- **로더**: `load_ucr(series=1)` 또는 `load_ucr(series="001_UCR_Anomaly_...txt")`

## 이상 자체가 평평한 구간인 시계열

153, 158, 169, 171, 172, 248번은 라벨된 이상 안에 test 구간에서 가장 긴 반복값 구간이 있고, 다른
어떤 구간보다 3배 이상 길다. 189번은 2샘플짜리 라벨이 끝나고 4샘플 뒤에 92샘플의 평평한 구간이
시작된다. 이 7개 중 5개에서는 같은 값이 반복된 길이만 세어도 탐지기 20개를 모두 이긴다. 그래서
여기서 높은 점수는 미묘한 이상을 찾는 능력보다 평평한 구간에 대한 민감도를 보여 준다
([점검](https://github.com/Denny-Hwang/TSAD-Forge/blob/main/reports/frozen_stretches_20261224.md), 학습 구간은 확인하지 않음).

## 설계 의도와 주의

- 이 아카이브는 기존 벤치마크의 결함(사소한 이상, 잘못된 라벨, 과도한 사전 정보)을
  비판하며 만들어졌다 — **시계열당 이상 정확히 1개** 규약.
- 단일 이상 규약 때문에 event-F1 등 event-level 지표는 이 데이터셋에서 이분법적으로
  동작한다. VUS-PR 해석 시 참고.
- DISTORTED/NOISE 접두 파일들은 동일 원본의 변형판 — 독립적인 250개가 아니다. 200개가 기록,
  학습 길이, 라벨된 이상이 같은 92개 묶음에 속해 독립 단위는 142개다. 리더보드는 묶음마다 하나로
  평균한다 ([방법론](../methodology.md#counting-once)).
- **고정 체크섬 없음**: 내려받은 파일을 알려진 아카이브 판본과 대조하지 않는다.