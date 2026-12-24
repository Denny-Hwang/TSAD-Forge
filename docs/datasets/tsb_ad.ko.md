# TSB-AD-U / TSB-AD-M

**어떤 데이터인가?** 메가 벤치마크: 40개 공개 데이터셋(웹 트래픽, 의료, 산업 등)에서 재라벨링·큐레이션한 단변량 1,070개 + 다변량 200개, 고정 train/test 프로토콜 포함. TSAD의 *표준 시험지*에 가장 가깝다.

- **출처**: TheDatumOrg/TSB-AD (Liu & Paparrizos, NeurIPS 2024)
- **구성**: 40개 데이터셋에서 큐레이션한 1070개(U, 단변량) / 200개(M, 다변량) 시계열.
  파일명에 train 길이 인코딩: `..._tr_<N>_1st_<firstAnomaly>.csv`
- **라이선스**: Apache-2.0
- **다운로드**: `tsad-forge download tsb_ad_u` / `tsb_ad_m`
  (호스팅: https://www.thedatum.org/datasets/ — 방화벽 환경에서는 수동 다운로드 후
  `data/tsb_ad_u/`에 압축 해제)
- **로더**: `load_tsb_ad(filename="...", variant="u")`

## 프로토콜 참조 표준

본 저장소는 TSB-AD의 평가 프로토콜(공식 train/test 분할, VUS-PR 주지표)을 참조 표준으로
삼는다 (CLAUDE.md §0). M2의 지표 구현은 TSB-AD 공식 구현과 수치 일치를 테스트로 검증한다.

## 독립 데이터셋과의 중복

TSB-AD는 이 저장소가 따로 로드하는 데이터셋에서 큐레이션되었다. 값 수준 비교 결과 1,070개 중
369개가 독립 엔티티(UCR, SMD, NAB, SMAP, MSL, MGAB)의 정확한 사본이며, TSB-AD 자체 train/test
분할을 쓴다. 주 리더보드는 독립 데이터셋 사본을 남기고 TSB-AD를 별도 트랙으로 보고한다 —
[방법론](../methodology.md#counting-once) 참조. 이 수는 재검토 중이다: 27개가 더 사본으로 보인다
([대표 수치](../headline-numbers.md#under-review)).

**라이선스 게이트.** TSB-AD 저장소는 Apache-2.0이지만 그것이 큐레이션한 데이터셋은 각자의
조건을 가지며, 아카이브에는 독립 데이터셋으로는 접근이 제한된 Yahoo S5(259개)와 SWaT 샘플도
들어 있다. 이 저장소에 라이선스가 문서화된 원천(UCR, SMD, NAB, SMAP, MSL, MGAB, PSM)의
시리즈만 리더보드에 쓰고, 나머지 원천은 확인될 때까지 제외한다(평가된 1,521개 엔티티 중 667개).
따라서 여기의 TSB-AD 결과는 부분집합이며 TSB-AD 논문의 수치와 비교할 수 없다.
