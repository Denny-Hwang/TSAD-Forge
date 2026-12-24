"""BYOD 로더: CSV/parquet 파일을 TSADDataset으로 변환 (CLAUDE.md §2).

- `timestamp` 열(옵션): 정렬에만 사용하고 값 행렬에서 제외.
- `label` 열(옵션): test 라벨. 없으면 전부 0으로 두고 meta["has_labels"]=False.
- train/test 분할: 라벨이 없으면 앞 train_ratio 구간을 train으로 사용.
  라벨이 있으면 첫 이상 이전 구간까지를 train 후보로 쓰되 최소 비율을 보장.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tsad_forge.data.schema import TSADDataset

TIMESTAMP_COLS = ("timestamp", "time", "datetime", "date")
LABEL_COLS = ("label", "labels", "is_anomaly", "anomaly")


def read_frame(
    path: str | Path,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray | None]:
    """파일을 (수치 채널, timestamps, labels)로 읽는다. 결측(NaN)은 채우지 않고 그대로 둔다.

    timestamp/label 열이 없으면 해당 항목은 None. 결측 위치가 필요한 호출자(detect)와
    보간된 배열이 필요한 load_file이 함께 쓴다.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif path.suffix.lower() in {".csv", ".txt"}:
        df = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported file type: {path.suffix} (use .csv or .parquet)")

    ts_col = next((c for c in df.columns if c.lower() in TIMESTAMP_COLS), None)
    timestamps = None
    if ts_col is not None:
        df = df.sort_values(ts_col).reset_index(drop=True)
        timestamps = df[ts_col].to_numpy()  # 스키마에 보존 (불규칙 샘플링 정보 유지)
        df = df.drop(columns=[ts_col])

    label_col = next((c for c in df.columns if c.lower() in LABEL_COLS), None)
    if label_col is not None:
        labels = df[label_col].to_numpy().astype(int)
        df = df.drop(columns=[label_col])
    else:
        labels = None

    channels = df.select_dtypes(include=[np.number])
    if channels.shape[1] == 0:
        raise ValueError("no numeric columns found in file")
    return channels, timestamps, labels


def interpolate_missing(values: np.ndarray) -> np.ndarray:
    """결측은 선형 보간 (문서화된 기본 동작)."""
    if not np.isnan(values).any():
        return values
    return pd.DataFrame(values).interpolate(limit_direction="both").to_numpy(dtype=np.float64)


def load_file(path: str | Path, train_ratio: float = 0.3) -> TSADDataset:
    path = Path(path)
    channels, timestamps, labels = read_frame(path)
    has_labels = labels is not None
    labels_full = labels if labels is not None else np.zeros(len(channels), dtype=int)
    values = interpolate_missing(channels.to_numpy(dtype=np.float64))

    split = int(len(values) * train_ratio)
    if has_labels:
        anomalous = np.flatnonzero(labels_full)
        if anomalous.size and anomalous[0] < split:
            split = int(anomalous[0])  # train은 정상 구간만 (unsupervised 가정)
    split = max(split, min(10, len(values) // 2))

    return TSADDataset(
        train=values[:split],
        test=values[split:],
        labels=labels_full[split:],
        train_timestamps=timestamps[:split] if timestamps is not None else None,
        test_timestamps=timestamps[split:] if timestamps is not None else None,
        meta={
            "name": path.stem,
            "source_url": str(path),
            "license": "user-provided",
            "citation": "",
            "has_labels": has_labels,
            "train_ratio": split / max(len(values), 1),
        },
    )
