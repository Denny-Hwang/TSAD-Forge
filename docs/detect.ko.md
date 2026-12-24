# 어떤 경보를 보러 가야 하나 — `tsad-forge detect`

`tsad-forge run`은 탐지기를 채점한다. `tsad-forge detect`는 그다음 질문에 답한다.
**어느 구간을 사람이 봐야 하고, 그 구간의 센서 값은 설비를 판단할 만큼 믿을 수 있는가?**

```bash
tsad-forge detect my_sensors.csv --train-end 2024-03-01 --out segments.json
```

라벨은 필요 없다. `--train-end` 이전 구간(또는 파일 앞쪽 `--train-ratio` 비율)을 정상 운전으로
가정한다. 임계값은 그 구간 점수의 split-conformal 분위수다(`--alpha`, 기본 1 %,
[ch08](learn/ch08_thresholding.md) 참고).

## 점수만으로는 부족한 이유

이상 점수는 그 구간이 얼마나 드문지를 잰다. 설비 고장과, 부하 운전 중 마지막 값을 계속 반복하는
데이터 수집기를 구분하지 못한다. 둘 다 정상에서 멀고, 멈춘 쪽은 정상으로 돌아오지 않아 점수가 더
높게 나오기도 한다. 결측도 채점 전에 보간되므로 같은 문제가 있다.

그래서 구간마다 보간 전 원래 값에서 얻은 근거를 함께 낸다.

| 열 | 뜻 |
|---|---|
| `start`, `end`, `start_index`, `end_index` | 구간의 첫 샘플과 마지막 샘플(양 끝 포함, `start`/`end`는 timestamp 열이 있을 때) |
| `peak_score` | 구간 안 최고 점수 |
| `frozen_fraction` | 평소 움직이던 채널의 절반 이상이 `--min-run` 샘플 넘게 같은 값을 반복한 샘플의 비율 |
| `missing_fraction` | 채널 절반 이상에 값이 없는 샘플의 비율 |
| `triage` | 구간의 절반 이상이 멈췄거나 비었으면 `check_telemetry`, 아니면 `review_asset` |
| `top_channels` | 정상 평균에서 가장 멀리 벗어난 채널 최대 3개(학습 구간 표준편차 기준) |

학습 구간에서 값이 바뀐 스텝이 절반 이상인 채널만 평소 움직이는 채널로 본다. 상태 비트와 설정값은
정상 운전에서도 오래 멈춰 있으므로 멈춤 판정에서 뺀다.

## 학습 구간을 바꾸면 목록도 바뀌나

임계값과 채널별 눈금은 정상이라고 정한 구간에서 나온다. 그 구간을 다르게 잡으면 경보가 빠지거나
순서가 바뀔 수 있으므로, 순서를 믿고 움직이기 전에 확인한다.

```bash
tsad-forge detect my_sensors.csv --train-end 2024-03-01 --train-sensitivity
tsad-forge detect my_sensors.csv --train-end 2024-03-01 \
    --compare-train-end 2024-02-01 --compare-train-end 2024-02-15
```

`--train-sensitivity`는 정상 구간의 앞 절반, 뒤 절반, 앞 3/4, 뒤 3/4로 각각 다시 학습한다.
`--compare-train-end`(여러 번 쓸 수 있음)는 파일 시작부터 그 날짜까지로 학습한다. 시험 구간은 그대로
두고 어느 학습 구간도 `--train-end`를 넘지 않으므로, 판정할 데이터로 학습하는 일은 없다. 두 날짜를
비교하려면 늦은 쪽을 `--train-end`로 준다.

아래는 [ch09](learn/ch09_industrial.md) 노트북의 합성 펌프 데이터에서, 평소의 구간 표 다음에 나오는
출력이다.

```text
Same test span, 4 other train window(s) inside the normal span:
    window  n_train  flagged_share  counted  alarms_held  alarms_not_in_list
first half      300          0.273     True            5                   3
 last half      300          0.166     True            5                   0
 first 3/4      450          0.173     True            4                   1
  last 3/4      450          0.159     True            5                   0

              start          triage  windows_held  rank rank_range
2024-01-30 11:00:00    review_asset             3     4        4-5
2024-02-11 17:00:00    review_asset             4     3        3-4
2024-02-17 00:00:00    review_asset             4     5        2-5
2024-02-22 02:00:00 check_telemetry             4     1        1-1
2024-02-24 14:00:00    review_asset             4     2        2-3
4 of 5 alarm(s) hold in all 4 counted window(s)
3 of 10 pair(s) of alarms change order in at least one window
```

| 열 | 뜻 |
|---|---|
| `windows_held` | 이 경보를 낸 샘플의 절반 이상이 다시 표시된 학습 구간의 수(`counted`인 것만) |
| `rank`, `rank_range` | 목록에서 `peak_score` 순위, 그리고 모든 학습 구간에서 가장 높았던 순위와 가장 낮았던 순위(파일 출력에서는 `rank_min`, `rank_max`) |
| `counted` | 시험 구간의 절반 이상을 표시하면 `False`. 거의 모든 경보를 확인해 주는 셈이라 세지 않는다 |
| `alarms_not_in_list` | 목록에는 없는데 이 학습 구간에서만 난 경보의 수 |

여기서 세 번째 경보(펌프 과열)는 맨 끝 순위다. 정상 구간 안의 더운 시기 전까지만 학습하면 2위가
된다. 얼마나 급한지는 그 더운 시기를 정상으로 볼지에 달렸고, 설비를 아는 사람만 답할 수 있다.

- 모든 구간에서 유지된 경보는 학습 구간 선택에 좌우되지 않는다. 그래도 고장이 아닐 수는 있다.
- 빠진 경보가 거짓이라는 뜻은 아니다. 다른 경보를 본 다음에 볼 경보다.
- 어떤 학습 구간에서 `alarms_not_in_list`가 여럿이면, 전체 구간에는 있는 운전 조건이 그 구간에는
  빠진 경우가 많다.
- `iforest`처럼 난수를 쓰는 탐지기에서는 변화의 일부가 우연이다.

## 알려 주지 않는 것

- `triage`는 누구에게 보낼지에 대한 힌트이지 진단이 아니다. `review_asset`이 고장을 뜻하지는
  않는다. 새 레시피나 운전 조건도 여기에 들어온다([ch09](learn/ch09_industrial.md)).
- `check_telemetry`는 설비가 정상이라는 뜻이 아니다. 이 구간에는 판단할 실측값이 부족하다는 뜻이다.
- 수집기가 정상처럼 보이는 값에서 멈추면 경보가 나지 않는다. 요약의
  `frozen_samples_without_alarm`이 그런 샘플 수다.
- 센서 값이 `--min-run` 샘플 이상 멈추거나 비면 그 경계에서 구간을 나눈다. 멈춘 구간 바로 뒤의
  고장은 따로 한 줄로 나온다. 더 짧은 끊김은 구간 안에 남으므로 라벨만 보지 말고 비율을 함께 본다.
- `ewma`처럼 지난 샘플을 평균하는 탐지기는 실제 값이 돌아온 뒤에도 몇 샘플 동안 점수가 높다. 멈춘
  구간 바로 뒤의 짧은 `review_asset` 줄은 이 잔향일 수 있다.
- `sub_pca` 같은 윈도 탐지기는 윈도 점수를 가운데 지점에 둔다. `tsad-forge run`의 기본값과 같다.
  그래서 경보가 사건보다 최대 윈도 절반만큼 먼저 시작할 수 있다.
- 시험 구간의 20 % 넘게 표시되면 학습 구간이 운전 조건을 담지 못했다는 경고가 나온다. 그것부터
  고친다.
