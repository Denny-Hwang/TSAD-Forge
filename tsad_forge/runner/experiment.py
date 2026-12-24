"""단일 실험 실행기: 데이터 로드 → 정규화 → fit → score → 임계값 → 지표 → 저장.

config(dict) 기반으로 동작하며 CLI(tsad_forge.cli)와 benchmarks/run_all.py가 공유한다.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tsad_forge.data.loaders.file import load_file
from tsad_forge.data.registry import load_dataset
from tsad_forge.data.schema import TSADDataset
from tsad_forge.evaluation.metrics import compute_metrics
from tsad_forge.evaluation.protocol import (
    check_scores,
    estimate_sliding_window,
    save_scores,
    set_seed,
    zscore_normalize,
)
from tsad_forge.evaluation.thresholding import (
    NEEDS_CALIBRATION,
    apply_threshold,
    calibration_shift,
    warn_if_shifted,
)
from tsad_forge.models._window import ALIGNMENTS, NATIVE_ALIGNMENT
from tsad_forge.models.base import BaseDetector
from tsad_forge.models.registry import get_model, get_model_class
from tsad_forge.runner import results as res
from tsad_forge.runner.environment import environment_fingerprint, resolve_device
from tsad_forge.runner.measure import PeakRssSampler, cuda_peak_mb, reset_cuda_peak
from tsad_forge.runner.protocols import protocol_defaults

DEFAULT_CONFIG: dict = {
    # score_alignment, threshold: 평가 프로토콜의 기본값 (runner/protocols.py)
    **protocol_defaults(),
    "model": "dummy",
    # 결과에 기록될 모델 이름 (None = model). 같은 모델의 설정 변형(ablation 등)을
    # 리더보드·중복 제거에서 별도 행으로 다루기 위한 라벨이다.
    "model_alias": None,
    "model_params": {},
    "data": "synthetic",
    "data_params": {},
    "seed": 0,
    "normalize": "zscore",
    # z-score 옵션: {std_floor: float, clip: float}. 빈 dict = 레거시 동작 (해시 불변)
    "normalize_params": {},
    # VUS buffer 최대 폭. 정수(레거시 100) 또는 "auto"(시계열별 ACF 주기 — TSB-AD 관례)
    "sliding_window": 100,
    # 실행 장치: "auto" | "cpu" | "cuda" | "cuda:N" | "mps". torch 모델에만 의미가 있고,
    # 해석된 값이 config에 기록된다 (runner/environment.py)
    "device": "auto",
    "legacy_pa": False,
    "results_dir": "benchmarks/results",
    "save_raw_scores": True,
}


def resolve_config(overrides: dict | None = None) -> dict:
    cfg: dict = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        existing = cfg.get(k)
        if k == "threshold":
            cfg[k] = _resolve_threshold(v, cfg[k])
        elif isinstance(v, dict) and isinstance(existing, dict):
            existing.update(v)
        else:
            cfg[k] = v
    return cfg


def _resolve_threshold(override: dict, default: dict) -> dict:
    """임계값 설정은 방법이 같을 때만 기본값과 병합한다.

    방법이 다르면 통째로 바꾼다 — 그러지 않으면 conformal의 alpha가 quantile 설정에 섞여
    같은 실험의 해시가 달라진다.
    """
    method = override.get("method")
    if method is None:
        unknown = set(override) - set(default)
        if unknown:
            raise ValueError(
                f"threshold setting {sorted(unknown)} needs a 'method' "
                f"(the default method is '{default['method']}')"
            )
        method = default["method"]
    return {**default, **override} if method == default["method"] else dict(override)


def resolve_alignment(requested: str | None, model_cls: type[BaseDetector], params: dict) -> str:
    """config의 score_alignment를 실험 정체성에 쓸 값으로 해석한다.

    요청이 그 모델의 v0.3 동작과 같거나(또는 정렬이 결과에 영향이 없으면) "native"를
    반환한다. 그래서 지점별 모델과 window=1 모델의 기존 결과는 해시가 바뀌지 않는다.
    """
    if "score_alignment" in params:
        raise ValueError("set score_alignment at the config top level, not in model_params")
    requested = requested or NATIVE_ALIGNMENT
    if requested not in (*ALIGNMENTS, NATIVE_ALIGNMENT):
        raise ValueError(
            f"unknown score_alignment '{requested}' "
            f"(expected one of {(*ALIGNMENTS, NATIVE_ALIGNMENT)})"
        )
    native = model_cls.native_alignment
    if requested == native or not _has_window(model_cls, params):
        return NATIVE_ALIGNMENT
    return requested


def _has_window(model_cls: type[BaseDetector], params: dict) -> bool:
    """정렬이 점수를 바꾸는 모델인가 (지점별 모델과 window=1은 아니다)."""
    if model_cls.native_alignment is None:
        return False
    sig = inspect.signature(model_cls.__init__).parameters.get("window")
    return params.get("window", sig.default if sig is not None else None) != 1


def load_data(cfg: dict) -> TSADDataset:
    data = cfg["data"]
    params = cfg.get("data_params", {})
    if isinstance(data, str) and (data.endswith((".csv", ".txt", ".parquet", ".pq"))):
        return load_file(data, **params)
    # 레지스트리 데이터셋: 시드가 있는 생성기(synthetic)에는 시드 전달
    if data == "synthetic" and "seed" not in params:
        params = {**params, "seed": cfg["seed"]}
    return load_dataset(data, **params)


@dataclass(frozen=True)
class RunPlan:
    """실행 전 확정되는 실험 정체성 (resume 판정·실패 기록·스케줄링에 사용)."""

    cfg: dict
    cfg_hash: str
    dataset: str
    channel: str
    uses_torch: bool

    @property
    def name(self) -> str:
        """결과에 기록되는 모델 이름 (model_alias 우선)."""
        return str(self.cfg.get("model_alias") or self.cfg["model"])

    @property
    def run_id(self) -> str:
        return res.run_id(self.name, self.dataset, self.channel, self.cfg["seed"], self.cfg_hash)

    @property
    def results_dir(self) -> Path:
        return Path(self.cfg["results_dir"])

    def exists(self) -> bool:
        return res.result_exists(
            self.results_dir,
            self.name,
            self.dataset,
            self.channel,
            self.cfg["seed"],
            self.cfg_hash,
        )


def plan_experiment(overrides: dict | None = None) -> RunPlan:
    """config를 해석해 실험 정체성을 확정한다 (데이터 로드·학습 없음, 빠름)."""
    cfg = resolve_config(overrides)
    model_cls = get_model_class(cfg["model"])
    # 장치는 해시 전에 해석한다: 같은 config라도 cpu/cuda 결과는 다른 실험이다
    cfg["device"] = resolve_device(cfg.get("device"), model_cls.uses_torch)
    # 구현 버전은 사용자가 고르는 값이 아니라 코드가 정한다 (재구현 시 결과 분리)
    cfg["model_version"] = int(model_cls.model_version)
    cfg["score_alignment"] = resolve_alignment(
        cfg.get("score_alignment"), model_cls, cfg.get("model_params") or {}
    )
    # 실제로 적용된 정렬 (해시에는 들어가지 않는 기록; 정렬이 없는 모델은 "pointwise")
    if not _has_window(model_cls, cfg.get("model_params") or {}):
        cfg["score_alignment_used"] = "pointwise"
    elif cfg["score_alignment"] == NATIVE_ALIGNMENT:
        cfg["score_alignment_used"] = model_cls.native_alignment
    else:
        cfg["score_alignment_used"] = cfg["score_alignment"]
    cfg_hash = res.experiment_hash(cfg)
    dataset_name = Path(str(cfg["data"])).stem if "." in str(cfg["data"]) else str(cfg["data"])
    dp = cfg.get("data_params", {})
    # 데이터셋별 하위 단위 식별자 (smd: machine, smap/msl: channel, ucr: series ...)
    channel = str(
        dp.get("channel")
        or dp.get("machine")
        or dp.get("series")
        or dp.get("experiment")
        or dp.get("filename")
        or dp.get("rel_path")
        or "all"
    ).replace("/", "_")
    return RunPlan(cfg, cfg_hash, dataset_name, channel, bool(model_cls.uses_torch))


def run_experiment(
    overrides: dict | None = None, *, force: bool = False, verbose: bool = True
) -> dict | None:
    """단일 (model, data, seed) 실험. resume 대상이면 None을 반환하고 건너뜀."""
    plan = plan_experiment(overrides)
    cfg, cfg_hash = plan.cfg, plan.cfg_hash
    results_dir, dataset_name, channel = plan.results_dir, plan.dataset, plan.channel
    model_cls = get_model_class(cfg["model"])

    if not force and plan.exists():
        if verbose:
            print(
                f"[resume] skip {cfg['model']} on {dataset_name} "
                f"(seed={cfg['seed']}, config={cfg_hash}) — result exists. Use --force to rerun."
            )
        return None

    set_seed(cfg["seed"])
    ds = load_data(cfg)

    train, test = ds.train, ds.test
    if cfg["normalize"] == "zscore":
        train, test = zscore_normalize(train, test, **(cfg.get("normalize_params") or {}))
    elif cfg["normalize"] not in (None, "none"):
        raise ValueError(f"unknown normalize '{cfg['normalize']}' (expected 'zscore' or 'none')")

    model_kwargs = dict(cfg.get("model_params", {}))
    if model_cls.accepts_device:
        model_kwargs.setdefault("device", cfg["device"])
    if model_cls.native_alignment is not None:
        model_kwargs["score_alignment"] = cfg["score_alignment"]
    model = get_model(cfg["model"], seed=cfg["seed"], **model_kwargs)

    # 계측 (measure.py): 타이머 구간 안에 프로파일러 없음, RSS는 스레드 샘플링,
    # CUDA 실행 시에만 정확한 피크 VRAM을 병기.
    cuda_tracking = reset_cuda_peak()
    with PeakRssSampler() as mem:
        t0 = time.perf_counter()
        model.fit(train)
        runtime_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        scores = model.score(test)
        runtime_score_s = time.perf_counter() - t0
    runtime_s = runtime_fit_s + runtime_score_s
    peak_vram = cuda_peak_mb() if cuda_tracking else None
    # NaN/inf 점수는 여기서 실패로 처리 — 붕괴한 모델이 지표를 얻지 못하게 한다
    scores = check_scores(scores, len(test))

    th_cfg = dict(cfg["threshold"])
    method = th_cfg.pop("method")
    train_scores = None
    if method in NEEDS_CALIBRATION:
        # 보정용 train(정상) 점수 — 임계값 비용이므로 fit/score 런타임에 불포함
        train_scores = check_scores(model.score(train), len(train))
        shift = calibration_shift(train_scores, scores)
        warn_if_shifted(shift, method)
    threshold, preds = apply_threshold(scores, method=method, train_scores=train_scores, **th_cfg)

    sliding_window = cfg.get("sliding_window", 100)
    if sliding_window == "auto":
        sliding_window = estimate_sliding_window(ds.test)
    has_labels = ds.meta.get("has_labels", True) and ds.labels.sum() > 0
    metrics = (
        compute_metrics(
            scores,
            ds.labels,
            threshold=threshold,
            legacy_pa=cfg["legacy_pa"],
            sliding_window=int(sliding_window),
        )
        if has_labels
        else {}
    )
    metrics["threshold"] = threshold
    metrics["n_predicted_anomalies"] = int(preds.sum())
    # 진단 지표 (diag_ 접두사 — 리더보드 지표 목록에서 제외된다):
    # 정규화 후 test 입력의 최대 |값|. 수만 단위면 거의-상수 train 채널이 점수를
    # 지배하고 있다는 신호다 (normalize_params.std_floor로 완화).
    metrics["diag_test_input_absmax"] = float(np.abs(test).max()) if test.size else 0.0
    metrics["diag_vus_window"] = float(sliding_window)
    if train_scores is not None:
        # test 점수 중앙값의 train 분위 (0.5 = 같은 분포). 1에 가까우면 보정이 깨진 것이다
        metrics["diag_calibration_shift"] = shift

    # 모델이 남긴 진단 지표 (예: 예측 기반 Gen5 어댑터의 fc_mase/fc_wql/fc_crps).
    # 탐지 지표와 나란히 저장해 "예측 잘함 == 탐지 잘함"인지 검증할 수 있게 한다
    # (docs/benchmarks/forecasting-benchmarks.md).
    for k, v in (getattr(model, "diagnostics_", None) or {}).items():
        metrics[str(k)] = float(v)

    if cfg.get("save_raw_scores", True):
        rid = plan.run_id
        save_scores(scores, ds.labels, results_dir / "scores" / f"{rid}.npz")

    res.write_result(
        results_dir,
        metrics,
        model=plan.name,
        generation=type(model).generation,
        dataset=dataset_name,
        channel=channel,
        seed=cfg["seed"],
        runtime_s=round(runtime_s, 4),
        runtime_fit_s=round(runtime_fit_s, 4),
        runtime_score_s=round(runtime_score_s, 4),
        peak_mem_mb=round(mem.peak_mb, 2),
        peak_vram_mb=round(peak_vram, 2) if peak_vram is not None else None,
        data_hash=res.config_hash({"data": cfg["data"], "data_params": cfg.get("data_params", {})}),
        cfg_hash=cfg_hash,
        config=cfg,
        environment=environment_fingerprint(cfg["device"]),
    )

    if verbose:
        print(
            f"model={cfg['model']} ({type(model).generation})  data={dataset_name}  seed={cfg['seed']}"
        )
        print(f"runtime={runtime_s:.3f}s  config_hash={cfg_hash}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        if not has_labels:
            print("  (no labels — score/threshold outputs only)")

    return {"config": cfg, "config_hash": cfg_hash, "metrics": metrics, "scores": scores}
