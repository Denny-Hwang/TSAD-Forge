"""Leaderboard generation — styled HTML tables inside the markdown page.

The plain markdown table with 30 rows was hard to scan, so the generated page uses
HTML tables with (a) a colored generation badge per row, (b) a subtle row tint in the
generation's hue, and (c) a light sequential shading on the primary-metric column.
Values are seed averages; each row's config_hash resolves to the full configuration
in the results JSON (CLAUDE.md §9).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tsad_forge.evaluation.metrics import chance_adjusted, vus_pr_chance
from tsad_forge.models.cards import get_card
from tsad_forge.runner.aggregation import (
    EntityFilter,
    drop_duplicated_entities,
    group_of_entity,
    merge_variant_families,
)
from tsad_forge.runner.results import (
    LEGACY_ALIGNMENT,
    add_entity_column,
    frame_run_ids,
    load_all_results,
    normalized_ranks,
    shared_entities,
)
from tsad_forge.viz.charts import GEN_COLOR, GEN_LABEL

PRIMARY_METRIC = "vus_pr"
_BOOTSTRAP_N = 2000
_BOOTSTRAP_SEED = 0
# 리더보드 행 → 재현 설정(run JSON) 링크의 베이스 (CLAUDE.md §9)
_RESULTS_BLOB_URL = "https://github.com/Denny-Hwang/TSAD-Forge/blob/main/benchmarks/results"

# 10% tint of each generation hue for row backgrounds (readable zebra substitute)
_GEN_TINT = {
    "gen0": "rgba(82,81,78,0.07)",
    "gen1": "rgba(42,120,214,0.07)",
    "gen2": "rgba(235,104,52,0.07)",
    "gen3": "rgba(27,175,122,0.07)",
    "gen4": "rgba(237,161,0,0.09)",
    "gen5": "rgba(232,123,164,0.08)",
}

_TABLE_CSS = "border-collapse:collapse;width:100%;font-size:0.82rem;line-height:1.35;"
_TH = (
    "text-align:left;padding:6px 10px;border-bottom:2px solid #d5d5d2;"
    "background:#eef2f7;white-space:nowrap;"
)
_TD = "padding:5px 10px;border-bottom:1px solid #e8e8e6;"


def _badge(gen: str) -> str:
    color = GEN_COLOR.get(gen, "#52514e")
    label = gen.replace("gen", "Gen ")
    return (
        f'<span style="display:inline-block;padding:1px 8px;border-radius:10px;'
        f'background:{color};color:#ffffff;font-size:0.72rem;font-weight:600;"'
        f' title="{GEN_LABEL.get(gen, gen)}">{label}</span>'
    )


_FIDELITY_STYLE = {
    "simplified": "background:#fdecc8;color:#7a4b00;",
    "upstream_verified": "background:#d7f0e3;color:#0d5c3a;",
    "variant": "background:#ececea;color:#52514e;",
}


def _fidelity_badge(level: str) -> str:
    style = _FIDELITY_STYLE.get(level, "background:#eef2f7;color:#26425f;")
    return (
        f'<a href="../../models/" style="text-decoration:none;"><span style="padding:1px 7px;'
        f'border-radius:9px;font-size:0.72rem;{style}">{level}</span></a>'
    )


def _shade(value: float, vmax: float = 1.0) -> str:
    """Light sequential blue shading for the primary-metric cell."""
    if pd.isna(value):
        return ""
    alpha = 0.05 + 0.30 * max(0.0, min(float(value) / vmax, 1.0))
    return f"background:rgba(42,120,214,{alpha:.2f});"


def _wrap_head(h: str) -> str:
    return h.replace("/", "/<br>") if len(h) > 14 and "/" in h else h


def _bootstrap_ci(row: pd.Series, n_boot: int = _BOOTSTRAP_N) -> tuple[float, float]:
    """엔티티 축 bootstrap 95% CI (리뷰 P1 — 불확실성 없는 mean 단독 표기 금지).

    엔티티 3개 미만이면 CI가 무의미하므로 (nan, nan)을 반환한다.
    """
    vals = row.dropna().to_numpy()
    if len(vals) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def friedman_pvalue(pivot: pd.DataFrame) -> tuple[float, int, int] | None:
    """공통 엔티티에서의 Friedman 검정. (p, n_models, n_entities) 또는 None.

    "모델 간 순위 차이가 우연 수준인가"에 대한 전역 검정 — CD 다이어그램의 수치 근거.
    커버리지가 이질적일 때(예: DL 프로파일은 소수 엔티티만 실행) 전 모델 교집합이
    비어버리므로, CD 다이어그램과 같은 규칙으로 최대 커버리지의 90% 이상인 모델만
    남긴 뒤 그 안에서 무결측 열을 취한다.
    """
    coverage = pivot.notna().sum(axis=1)
    core = pivot.loc[coverage >= 0.9 * coverage.max()]
    complete = core.loc[:, core.notna().all(axis=0)]
    if complete.shape[0] < 3 or complete.shape[1] < 3:
        return None
    _, p = stats.friedmanchisquare(*[complete.loc[idx].to_numpy() for idx in complete.index])
    return float(p), complete.shape[0], complete.shape[1]


_SERIES_KEY = ["dataset", "channel", "data_hash"]


def chance_levels(df: pd.DataFrame, results_dir: str | Path) -> pd.DataFrame:
    """Chance-level VUS-PR per series: index (dataset, channel, data_hash), columns chance, source.

    ``source`` says where the value comes from, in order of preference:

    - ``stored``: ``diag_vus_pr_chance`` written by the run (v0.4 results);
    - ``labels``: closed form recomputed from the labels in ``scores/<run_id>.npz``;
    - ``dummy``: the random-score baseline's VUS-PR on that series, a sampled estimate used
      only when neither of the above is available.
    """
    parts = []
    stored = df[df["metric"] == "diag_vus_pr_chance"].groupby(_SERIES_KEY)["value"].mean()
    parts.append(stored.to_frame("chance").assign(source="stored"))
    windows = df[df["metric"] == "diag_vus_window"].drop_duplicates(_SERIES_KEY)
    scores_dir = Path(results_dir) / "scores"
    rows = {}
    if scores_dir.exists():
        todo = windows[~windows.set_index(_SERIES_KEY).index.isin(stored.index)]
        for key, run, w in zip(
            todo[_SERIES_KEY].itertuples(index=False, name=None),
            frame_run_ids(todo),
            todo["value"],
            strict=True,
        ):
            npz = scores_dir / f"{run}.npz"
            if npz.exists():
                labels = np.load(npz)["labels"]
                # same cap as compute_metrics
                rows[key] = vus_pr_chance(labels, min(int(w), max(len(labels) // 4, 1)))
    if rows:
        idx = pd.MultiIndex.from_tuples(rows, names=_SERIES_KEY)
        parts.append(pd.DataFrame({"chance": list(rows.values()), "source": "labels"}, index=idx))
    dummy = df[(df["metric"] == PRIMARY_METRIC) & (df["model"] == "dummy")]
    parts.append(
        dummy.groupby(_SERIES_KEY)["value"].mean().to_frame("chance").assign(source="dummy")
    )
    out = pd.concat([p for p in parts if len(p)] or parts[:1])
    return out[~out.index.duplicated()]


def adjusted_pivot(
    results_dir: str | Path,
    exclude: EntityFilter | set[tuple[str, str]] | None = None,
    variant_families: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """(pivot of chance-adjusted VUS-PR, number of series per chance source).

    Adjusted per series before any averaging: ``(VUS-PR - chance) / (1 - chance)``. The
    published VUS-PR is not changed; 0 means no better than random scores on that series.
    """
    df = drop_duplicated_entities(load_all_results(results_dir), exclude)
    chance = chance_levels(df, results_dir)
    m = add_entity_column(df[df["metric"] == PRIMARY_METRIC])
    if variant_families:
        m = merge_variant_families(m)
    m = m.join(chance, on=_SERIES_KEY)
    m = m[m["chance"] < 1.0]
    m["value"] = chance_adjusted(m["value"], m["chance"])
    pivot = m.pivot_table(
        index=["generation", "model"], columns="entity", values="value", aggfunc="mean"
    )
    sources = m.drop_duplicates(_SERIES_KEY)["source"].value_counts()
    return pivot, {str(k): int(v) for k, v in sources.items()}


def _chance_note(sources: dict[str, int]) -> str:
    how = {
        "stored": "closed form, stored with the run",
        "labels": "closed form, from the labels stored with the raw scores",
        "dummy": "estimated by the `dummy` random-score row",
    }
    detail = "; ".join(f"{how[k]}: {n} series" for k, n in sources.items())
    return (
        "`chance-adj.` rescales VUS-PR per series so that 0 is what random scores get and 1 is"
        " perfect: (VUS-PR − chance) / (1 − chance), the adjustment of AutoVUS (Sylligardos et"
        " al., arXiv:2611.30385) applied to our fixed buffer. Chance grows with the anomaly ratio"
        f" and the buffer width, so raw means favor datasets with many anomalies. Chance level"
        f" here: {detail}."
    )


def _alignment_note(df: pd.DataFrame) -> str:
    # the 2026-12-24 runs recorded "end" for knn, whose default window of 1 has no alignment
    pointwise = (df["model"] == "knn") & (df["score_alignment"] == "end")
    used = set(df.loc[~pointwise, "score_alignment"].astype(str)) - {"pointwise"}
    old = (
        "the v0.3 rule (window score on the window's last point, except `matrix_profile`, which"
        " takes the maximum over covering windows)"
    )
    if used == {LEGACY_ALIGNMENT}:
        return (
            f"**Score alignment.** These runs use {old}. It is not the same for every detector and"
            " favors `matrix_profile`; v0.4 runs use one rule for all"
            " (see [methodology](../methodology.md))."
        )
    if len(used) <= 1:
        return f"**Score alignment.** All windowed detectors use `{next(iter(used), 'center')}`."
    names = ", ".join(f"`{u}`" if u != LEGACY_ALIGNMENT else old for u in sorted(used))
    return (
        f"**Warning: this page mixes score alignments** ({names}). Rows are not comparable until"
        " every model is run with the same setting (`run_all.py --protocol`)."
    )


def build_leaderboard(
    results_dir: str | Path,
    metric: str = PRIMARY_METRIC,
    exclude: EntityFilter | set[tuple[str, str]] | None = None,
    variant_families: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pivot, summary) frames.

    pivot: index=(generation, model), columns=entity, values=metric (seed mean)
    summary: per-model mean metric, mean rank, entity coverage, runtime, config refs
    variant_families: average UCR copies of one recording into one entity (v0.4). ``False``
    counts all 250 archive series separately, as v0.3 did.
    """
    df = load_all_results(results_dir)
    if df.empty:
        raise FileNotFoundError(f"no results under {results_dir}")
    # exclude: (dataset, channel) pairs counted elsewhere (see runner/aggregation.py)
    df = drop_duplicated_entities(df, exclude)
    m = df[df["metric"] == metric]
    if m.empty:
        raise ValueError(f"metric '{metric}' not found in results")
    m = add_entity_column(m)
    n_series = m["entity"].nunique()
    if variant_families:
        m = merge_variant_families(m)

    pivot = m.pivot_table(
        index=["generation", "model"], columns="entity", values="value", aggfunc="mean"
    )
    ci = pivot.apply(_bootstrap_ci, axis=1)
    shared = shared_entities(pivot)
    summary = pd.DataFrame(
        {
            f"mean_{metric}": pivot.mean(axis=1),
            "ci_lo": ci.str[0],
            "ci_hi": ci.str[1],
            # 원시 평균 순위는 entity별 참가 모델 수가 달라 척도가 섞인다 — 참고용
            "mean_rank": pivot.rank(ascending=False, axis=0).mean(axis=1),
            # 정렬 기준: entity별 [0,1] 정규화 순위의 평균 (0=최고)
            "norm_rank": normalized_ranks(pivot).mean(axis=1),
            # 전 모델 공통 entity에서의 평균 — 커버리지 편향 없는 유일한 직접 비교
            f"shared_{metric}": pivot[shared].mean(axis=1) if shared else np.nan,
            "n_entities": pivot.notna().sum(axis=1),
        }
    ).sort_values(["norm_rank", "mean_rank"])
    runtime = (
        df[df["metric"] == metric]
        .groupby(["generation", "model"])["runtime_s"]
        .mean()
        .rename("mean_runtime_s")
    )
    summary = summary.join(runtime)
    cfg = (
        df.groupby(["generation", "model"])["config_hash"]
        .agg(lambda s: ",".join(sorted(set(s))[:3]))
        .rename("config_hash")
    )
    summary = summary.join(cfg)
    # 대표 run_id — config 셀이 실제 재현 설정(run JSON)으로 링크되게 (CLAUDE.md §9)
    # run_model 기준 → `<model>@mps` 행도 실제 파일명으로 링크된다
    first = df.sort_values(["dataset", "channel", "seed"]).groupby(["generation", "model"]).first()
    example = frame_run_ids(first).rename("example_run")
    summary = summary.join(example).round(4)
    summary["fidelity"] = [
        (get_card(str(model)) or {}).get("fidelity", "variant") for _, model in summary.index
    ]
    # attrs는 join/round를 거치며 보존이 보장되지 않으므로 마지막에 다시 붙인다
    summary.attrs["n_shared_entities"] = len(shared)
    summary.attrs["n_series"] = n_series
    summary.attrs["alignment_note"] = _alignment_note(df)
    summary.attrs["run_origin"] = _run_origin(df)
    summary.attrs["legacy_protocol"] = bool((df["score_alignment"] == LEGACY_ALIGNMENT).all())
    return pivot.round(4), summary


def _config_cell(cfg: str, link: str | None, example_run: str) -> str:
    """Config hash, linked to the run JSON in the repo (``link=None``) or to a release page;
    ``link=""`` means that the run files are not published, so there is nothing to link."""
    code = f'<code style="font-size:0.72rem;">{cfg}</code>'
    if link == "":
        return code
    href = link or f"{_RESULTS_BLOB_URL}/{example_run}.json"
    return f'<a href="{href}" title="example run JSON (full config + metrics)">{code}</a>'


def _summary_html(
    summary: pd.DataFrame,
    metric: str,
    config_link: str | None = None,
    macro: bool = False,
) -> str:
    adj = "adj" in summary.columns
    head_cells = "".join(
        f'<th style="{_TH}">{h}</th>'
        for h in [
            "generation",
            "model",
            "fidelity",
            f"mean {metric} [95% CI]",
            *([f"dataset-macro {metric}"] if macro else []),
            *([f"chance-adj. {'macro' if macro else 'mean'}"] if adj else []),
            f"shared-entity {metric}",
            "norm. rank",
            "entities",
            "runtime (s)",
            "config",
        ]
    )
    rows = []
    for idx, r in summary.iterrows():
        gen, model = str(idx[0]), str(idx[1])  # type: ignore[index]  # MultiIndex(gen, model)
        tint = _GEN_TINT.get(gen, "")
        adj_cell = "–" if not adj or pd.isna(r["adj"]) else f"{r['adj']:.3f}"
        cfg = str(r["config_hash"]).split(",")[0]
        ci = (
            f' <span style="font-size:0.72rem;color:#5f5e5b;">'
            f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]</span>"
            if pd.notna(r.get("ci_lo"))
            else ""
        )
        rows.append(
            f'<tr style="background:{tint}">'
            f'<td style="{_TD}white-space:nowrap;">{_badge(gen)}</td>'
            f'<td style="{_TD}font-weight:600;">{model}</td>'
            f'<td style="{_TD}">{_fidelity_badge(str(r["fidelity"]))}</td>'
            f'<td style="{_TD}{_shade(r[f"mean_{metric}"])}text-align:right;white-space:nowrap;">'
            f"{r[f'mean_{metric}']:.3f}{ci}</td>"
            + (
                f'<td style="{_TD}{_shade(r["macro"])}text-align:right;">{r["macro"]:.3f}</td>'
                if macro
                else ""
            )
            + (f'<td style="{_TD}text-align:right;">{adj_cell}</td>' if adj else "")
            + f'<td style="{_TD}text-align:right;">'
            + ("–" if pd.isna(r[f"shared_{metric}"]) else f'{r[f"shared_{metric}"]:.3f}')
            + "</td>"
            f'<td style="{_TD}text-align:right;">{r["norm_rank"]:.2f}</td>'
            f'<td style="{_TD}text-align:right;">{int(r["n_entities"])}</td>'
            f'<td style="{_TD}text-align:right;">{r["mean_runtime_s"]:.2f}</td>'
            f'<td style="{_TD}">{_config_cell(cfg, config_link, r["example_run"])}</td>'
            "</tr>"
        )
    return (
        f'<table style="{_TABLE_CSS}"><thead><tr>{head_cells}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _pivot_html(pivot: pd.DataFrame) -> str:
    entities = list(pivot.columns)
    head_cells = "".join(f'<th style="{_TH}">{h}</th>' for h in ["generation", "model"]) + "".join(
        f'<th style="{_TH}white-space:normal;min-width:86px;">{_wrap_head(e)}</th>'
        for e in entities
    )
    rows = []
    for idx, r in pivot.iterrows():
        gen, model = str(idx[0]), str(idx[1])  # type: ignore[index]  # MultiIndex(gen, model)
        tint = _GEN_TINT.get(gen, "")
        cells = "".join(
            f'<td style="{_TD}{_shade(r[e])}text-align:right;">'
            + ("–" if pd.isna(r[e]) else f"{r[e]:.3f}")
            + "</td>"
            for e in entities
        )
        rows.append(
            f'<tr style="background:{tint}">'
            f'<td style="{_TD}white-space:nowrap;">{_badge(gen)}</td>'
            f'<td style="{_TD}font-weight:600;">{model}</td>{cells}</tr>'
        )
    return (
        f'<div style="overflow-x:auto;"><table style="{_TABLE_CSS}">'
        f"<thead><tr>{head_cells}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _coverage_line(summary: pd.DataFrame, metric: str) -> str:
    n_shared = summary.attrs.get("n_shared_entities", 0)
    cov = summary["n_entities"]
    if cov.min() == cov.max():
        return f"Every model was run on the same {int(cov.max())} entities."
    head = (
        f"**Coverage differs across models** ({int(cov.min())}–{int(cov.max())} entities)."
        f" `mean {metric}` averages over *each model's own* entities and is not a fair"
        " cross-model comparison; `shared-entity` averages only over the"
        f" **{n_shared}** entities every model was run on"
    )
    tail = (
        ", and `norm. rank` is the per-entity rank rescaled to [0, 1] (0 = best) so that"
        " entities with different numbers of competitors are comparable."
    )
    if n_shared == 0:
        head += " (none here — no model set is fully comparable on this page)"
    return head + tail


_DL_BUDGET_NOTE = [
    '!!! warning "Gen3–4 rows are under-trained DL"',
    "    Deep-learning rows come from `configs/lite_dl.yaml`, a CPU smoke budget"
    " (3–5 epochs, window 32, no early stopping or tuning). Read them as"
    " **under-trained DL**: they understate what these models can do, and a Gen1–2"
    " model ranking above them here is not a generation verdict. The equal-budget"
    " profile is `configs/lite_dl_gpu.yaml` (see [methodology](../methodology.md)).",
    "",
]


_FOUNDATION_NOTE = [
    '!!! note "Gen5 foundation rows are zero-shot"',
    "    `moment`, `chronos`, `timesfm` and `timesfm3*` come from `configs/foundation.yaml`:"
    " pretrained weights, no training or fine-tuning on the target entity, CPU inference."
    " Inference is deterministic, so each cell is one run (no seed spread). The `timesfm3*`"
    " rows use TimesFM 3.0 weights, which are licensed for **non-commercial use only**;"
    " `timesfm` (2.5) is the Apache-2.0 alternative (see [models](../models.md)).",
    "",
]

_FOUNDATION_MODELS = ("moment", "chronos", "timesfm")


def _has_foundation_rows(summary: pd.DataFrame) -> bool:
    return any(str(m).startswith(_FOUNDATION_MODELS) for _, m in summary.index)


def _has_dl_rows(summary: pd.DataFrame) -> bool:
    gens = {str(g) for g, _ in summary.index}
    return bool(gens & {"gen3", "gen4", "gen5"})


# Release that holds the run files behind the full page, per protocol (None: not published yet)
FULL_SNAPSHOT_TAGS: dict[str, str | None] = {
    LEGACY_ALIGNMENT: "results-full-cpu-20261124",
    "v0.4": None,
}
_RELEASE_URL = "https://github.com/Denny-Hwang/TSAD-Forge/releases/tag"


def _run_origin(df: pd.DataFrame) -> str:
    """Dates and commits of the runs, for a page whose run files are not published."""
    days = sorted({str(t)[:10] for t in df["timestamp"].dropna()}) if "timestamp" in df else []
    commits = (
        sorted({str(c)[:7] for c in df["commit_hash"].dropna()}) if "commit_hash" in df else []
    )
    when = "" if not days else days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"
    return ", ".join(x for x in (when, f"commit {', '.join(commits)}" if commits else "") if x)


def _dataset_of(entity: str) -> str:
    """Source-dataset group used for macro averages (TSB-AD files map to their source)."""
    return group_of_entity(entity)


def _dataset_pivot(pivot: pd.DataFrame) -> pd.DataFrame:
    """entity 열을 데이터셋 단위로 평균낸 pivot (full 프로파일의 표 폭 축소용)."""
    groups = [_dataset_of(c) for c in pivot.columns]
    return pivot.T.groupby(groups).mean().T.round(4)


def _macro_by_dataset(pivot: pd.DataFrame) -> pd.Series:
    """데이터셋별 평균을 다시 평균 — 엔티티 수가 큰 데이터셋(TSB-AD-U 등)의 지배를 제거."""
    return _dataset_pivot(pivot).mean(axis=1)


def rank_robustness(pivot: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """How stable is each model's rank under different ways of aggregating the same results?

    A leaderboard rank is only meaningful together with the aggregation that produced it.
    For every model this returns the rank under (a) pooled entity mean, (b) dataset-macro
    mean, (c) mean normalized per-entity rank; the best/worst macro rank when each dataset
    is left out in turn (``lodo_*``); and a stratified bootstrap (resample entities within
    each dataset) 95% interval of the macro rank plus P(rank <= 3).
    Index/ordering: same as ``pivot``; ranks are 1 = best.
    """
    groups = pd.Series([_dataset_of(c) for c in pivot.columns], index=pivot.columns)
    by_ds = _dataset_pivot(pivot)
    rank = lambda s: s.rank(ascending=False, method="min")  # noqa: E731
    out = pd.DataFrame(
        {
            "rank_pooled": rank(pivot.mean(axis=1)),
            "rank_macro": rank(by_ds.mean(axis=1)),
            "rank_norm": normalized_ranks(pivot).mean(axis=1).rank(method="min"),
        }
    )
    lodo = pd.concat([rank(by_ds.drop(columns=d).mean(axis=1)) for d in by_ds.columns], axis=1)
    out["lodo_best"], out["lodo_worst"] = lodo.min(axis=1), lodo.max(axis=1)

    rng = np.random.default_rng(seed)
    cols_by_ds = [pivot.columns[groups.to_numpy() == d].to_numpy() for d in by_ds.columns]
    arr = pivot.to_numpy()
    pos = {c: i for i, c in enumerate(pivot.columns)}
    idx_by_ds = [np.array([pos[c] for c in cols]) for cols in cols_by_ds]
    ranks = np.empty((n_boot, len(pivot)))
    for b in range(n_boot):
        means = np.stack(
            [
                np.nanmean(arr[:, rng.choice(ix, size=len(ix), replace=True)], axis=1)
                for ix in idx_by_ds
            ],
            axis=1,
        ).mean(axis=1)
        ranks[b] = pd.Series(means).rank(ascending=False, method="min").to_numpy()
    out["boot_lo"] = np.percentile(ranks, 2.5, axis=0)
    out["boot_hi"] = np.percentile(ranks, 97.5, axis=0)
    out["p_top3"] = (ranks <= 3).mean(axis=0)
    return out.sort_values("rank_macro")


def _rk(x: float) -> str:
    return "–" if pd.isna(x) else str(int(round(float(x))))


def _robustness_html(rb: pd.DataFrame) -> str:
    adj = "rank_adj" in rb.columns
    heads = [
        "generation", "model", "rank: pooled", "rank: dataset-macro", "rank: norm.",
        *(["rank: chance-adj. macro"] if adj else []),
        "macro rank, leave-one-dataset-out", "macro rank, bootstrap 95%", "P(top-3)",
    ]  # fmt: skip
    head = "".join(f'<th style="{_TH}">{h}</th>' for h in heads)
    rows = []
    for idx, r in rb.iterrows():
        gen, model = str(idx[0]), str(idx[1])  # type: ignore[index]
        rows.append(
            f'<tr style="background:{_GEN_TINT.get(gen, "")}">'
            f'<td style="{_TD}white-space:nowrap;">{_badge(gen)}</td>'
            f'<td style="{_TD}font-weight:600;">{model}</td>'
            f'<td style="{_TD}text-align:right;">{_rk(r["rank_pooled"])}</td>'
            f'<td style="{_TD}text-align:right;">{_rk(r["rank_macro"])}</td>'
            f'<td style="{_TD}text-align:right;">{_rk(r["rank_norm"])}</td>'
            + (f'<td style="{_TD}text-align:right;">{_rk(r["rank_adj"])}</td>' if adj else "")
            + f'<td style="{_TD}text-align:right;">{_rk(r["lodo_best"])}–{_rk(r["lodo_worst"])}</td>'
            f'<td style="{_TD}text-align:right;">{_rk(r["boot_lo"])}–{_rk(r["boot_hi"])}</td>'
            f'<td style="{_TD}text-align:right;">{r["p_top3"]:.2f}</td></tr>'
        )
    return (
        f'<div style="overflow-x:auto;"><table style="{_TABLE_CSS}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _fmt_p(p: float) -> str:
    return "p < 1e-300 (float underflow)" if p < 1e-300 else f"p = {p:.2e}"


def _tsb_track_html(pivot_all: pd.DataFrame) -> str:
    """TSB-AD protocol track: mean VUS-PR over all U and all M series (no deduplication)."""
    cols_u = [c for c in pivot_all.columns if str(c).startswith("tsb_ad_u/")]
    cols_m = [c for c in pivot_all.columns if str(c).startswith("tsb_ad_m/")]
    tab = pd.DataFrame(
        {"u": pivot_all[cols_u].mean(axis=1), "m": pivot_all[cols_m].mean(axis=1)}
    ).sort_values("u", ascending=False)
    heads = [
        "generation",
        "model",
        f"TSB-AD-U ({len(cols_u)} series)",
        f"TSB-AD-M ({len(cols_m)} series)",
    ]
    head = "".join(f'<th style="{_TH}">{h}</th>' for h in heads)
    rows = []
    for idx, r in tab.iterrows():
        gen, model = str(idx[0]), str(idx[1])  # type: ignore[index]
        rows.append(
            f'<tr style="background:{_GEN_TINT.get(gen, "")}">'
            f'<td style="{_TD}white-space:nowrap;">{_badge(gen)}</td>'
            f'<td style="{_TD}font-weight:600;">{model}</td>'
            f'<td style="{_TD}{_shade(r["u"])}text-align:right;">{r["u"]:.3f}</td>'
            f'<td style="{_TD}{_shade(r["m"])}text-align:right;">{r["m"]:.3f}</td></tr>'
        )
    return (
        f'<div style="overflow-x:auto;"><table style="{_TABLE_CSS}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def leaderboard_markdown(
    results_dir: str | Path,
    metric: str = PRIMARY_METRIC,
    profile: str = "lite",
    overlap_file: str | Path | None = None,
    variant_families: bool = True,
) -> str:
    """Leaderboard page. ``profile='full'`` adds the per-source macro view, the rank
    robustness table and (with ``overlap_file``) the deduplicated primary aggregate.
    ``variant_families=False`` counts UCR copies of one recording separately (v0.3)."""
    if profile not in ("lite", "full"):
        raise ValueError(f"profile must be 'lite' or 'full', got {profile!r}")
    full = profile == "full"
    flt = None
    counts: dict[str, int] = {}
    if full:
        from tsad_forge.runner.aggregation import (
            is_license_verified,
            load_entity_filter,
        )

        flt = load_entity_filter(overlap_file, license_gate=True)
        raw, _ = build_leaderboard(results_dir, metric, variant_families=False)
        cols = list(raw.columns)
        n_lic = sum(not is_license_verified(*c.split("#")[0].partition("/")[::2]) for c in cols)
        n_dup = sum(
            tuple(c.split("#")[0].partition("/")[::2]) in flt.duplicates
            and is_license_verified(*c.split("#")[0].partition("/")[::2])
            for c in cols
        )
        counts = {"raw": len(cols), "license": n_lic, "dup": n_dup}
        from tsad_forge.runner.aggregation import EntityFilter

        pivot_all, _ = build_leaderboard(
            results_dir, metric, exclude=EntityFilter(frozenset(), True), variant_families=False
        )  # license gate only: the TSB-AD protocol track keeps duplicated series
    else:
        pivot_all = None
    pivot, summary = build_leaderboard(
        results_dir, metric, exclude=flt, variant_families=variant_families
    )
    adj_pivot, chance_note = None, ""
    if metric == PRIMARY_METRIC:
        adj_pivot, sources = adjusted_pivot(results_dir, flt, variant_families)
        chance_note = _chance_note(sources)
    n_series = summary.attrs["n_series"]
    legacy = summary.attrs["legacy_protocol"]
    proto = " --protocol v0.3" if legacy else ""
    tag = FULL_SNAPSHOT_TAGS[LEGACY_ALIGNMENT if legacy else "v0.4"]
    hbos_note = (
        " `hbos` was corrected in v0.4 (model version 2), so a rerun changes its row."
        if legacy
        else ""
    )
    alignment_note = summary.attrs["alignment_note"]
    # keep pivot rows in summary (rank) order
    pivot = pivot.loc[summary.index]
    fr = friedman_pvalue(pivot)
    friedman_line = (
        f"Friedman test across the {fr[1]} models with complete coverage of the"
        f" {fr[2]} shared entities: **{_fmt_p(fr[0])}** — "
        + (
            "model ranking differences are statistically significant overall; see the"
            " critical-difference diagram for which pairs are separable."
            if fr[0] < 0.05
            else "ranking differences are **not** statistically significant at this"
            " benchmark size; treat adjacent ranks as ties."
        )
        if fr
        else "Friedman test skipped: not enough models with complete shared-entity coverage."
    )
    if full:
        macro = _macro_by_dataset(pivot)
        n_groups = pivot.columns.map(_dataset_of).nunique()
        dedup_note = (
            " **Counting rules.** License gate: "
            + (f"{counts['license']} " if counts["license"] else "")
            + "TSB-AD series from source"
            " datasets without a license documented in this repository (e.g. Yahoo S5, SWaT,"
            " WSD, Exathlon) are excluded until their terms are verified."
            f" Each underlying series is counted once: {counts['dup']} further TSB-AD series that"
            " are value-identical copies of a standalone entity (UCR, SMD, NAB, SMAP, MSL, MGAB, PSM;"
            " `benchmarks/dataset_overlap.json`, a lower bound) are dropped and the standalone"
            " copy with its official split is kept."
            f" {counts['raw']:,} entities with a defined metric before filtering, {n_series:,}"
            f" after"
            + (
                f", in {len(pivot.columns):,} independent units: UCR series that are distorted or"
                " noisy copies of one recording are averaged into one unit"
                " (`tsad_forge/data/ucr_families.json`)."
                if len(pivot.columns) < n_series
                else "."
            )
            + f" The primary ordering is the mean VUS-PR macro-averaged over {n_groups}"
            " source datasets (each source weighs the same, however many entities it has);"
            " pooled and rank-based aggregations are in the rank-robustness table."
        )
        old_tag = FULL_SNAPSHOT_TAGS[LEGACY_ALIGNMENT]
        source = (
            f"Snapshot [`{tag}`]({_RELEASE_URL}/{tag}):"
            if tag
            else f"Protocol v0.4 runs ({summary.attrs['run_origin']}; run files not published as a"
            " snapshot yet, VUS-PR per series is in `benchmarks/full_v04_vus_pr.csv`;"
            f" the v0.3 runs stay in [`{old_tag}`]({_RELEASE_URL}/{old_tag})):"
        )
        head_note = [
            '!!! warning "Full profile — Gen0–2 on CPU only"',
            f"    {source}"
            f" the CPU part of `configs/full.yaml` (21 models, Gen0–2)."
            " **Gen3–5 (deep learning, SSM, foundation) are not part of this page** —"
            " they await the GPU run, so this page says nothing about whether newer"
            " generations beat older ones. The standalone SWaT, WADI and Yahoo S5 loaders had no"
            " local data (access-restricted, see the dataset cards)." + dedup_note,
            "",
        ]
        summary_view = summary.copy()
        summary_view["macro"] = macro.reindex(summary_view.index).round(4)
        rb = rank_robustness(pivot)
        if adj_pivot is not None:
            summary_view["adj"] = _macro_by_dataset(adj_pivot).reindex(summary_view.index)
            rb["rank_adj"] = summary_view["adj"].rank(ascending=False, method="min")
        summary_view = summary_view.sort_values("macro", ascending=False)
        link = f"{_RELEASE_URL}/{tag}" if tag else ""
        summary_html = _summary_html(summary_view, metric, config_link=link, macro=True)
        pivot_html = (
            _pivot_html(_dataset_pivot(pivot))
            + (
                "\n\n## Rank robustness\n\n"
                "A rank is only meaningful together with how it was aggregated. Ranks (1 = best)"
                " under each aggregation, the range of the macro rank when each source dataset"
                " is dropped in turn, and a stratified bootstrap (entities resampled within each"
                " source dataset, 1,000 draws, seed 0) 95% interval. Wide ranges mean the ordering"
                " of that model is **not** established by these data.\n\n"
                + _robustness_html(rb.loc[summary_view.index])
            )
            + (
                "\n\n## TSB-AD protocol track\n\n"
                "TSB-AD-U and TSB-AD-M series from license-verified sources only (no"
                " deduplication), mean VUS-PR per variant. This is a **subset** of TSB-AD, so it"
                " is not comparable with the TSB-AD paper's numbers. These series overlap the"
                " standalone datasets above, so do not add them to the primary aggregate.\n\n"
                + _tsb_track_html(pivot_all.loc[summary_view.index])
                if pivot_all is not None
                else ""
            )
        )
        pivot_title = "## Model × dataset (mean over the dataset's entities)"
        repro = (
            f"Reproduce with `python benchmarks/run_all.py --profile configs/full.yaml{proto}"
            " --models <Gen0–2 models>`"
            + (
                " or fetch the snapshot with `tsad-forge results fetch"
                f" --base-url {_RELEASE_URL.replace('/tag', '/download')}/{tag}`"
                " — each row's config hash resolves to the run JSON inside the snapshot."
                if tag
                else ", which writes one JSON per run under the config hash shown in each row."
            )
            + hbos_note
        )
    else:
        head_note = [
            '!!! warning "Lite profile — preview"',
            "    These numbers come from the **lite** subset (CI-sized: a handful of"
            " entities per dataset), not the full benchmark matrix. Means are shown with"
            " entity-bootstrap 95% CIs and an `entities` count — a mean over few entities"
            " with a wide CI is weak evidence. Do not quote ranks from this page without"
            " those qualifiers.",
            "",
        ]
        if adj_pivot is not None:
            summary["adj"] = adj_pivot.mean(axis=1).reindex(summary.index)
        summary_html = _summary_html(summary, metric)
        pivot_html = _pivot_html(pivot)
        pivot_title = "## Model × dataset"
        repro = (
            f"Reproduce with `python benchmarks/run_all.py --profile configs/lite.yaml{proto}`"
            f" (Gen0–2) and `--profile configs/lite_dl.yaml{proto}` (Gen3–4)"
            " — each row's config hash resolves to its full configuration in the results JSON."
            + hbos_note
        )
    lines = [
        f"# Leaderboard — {metric.upper().replace('_', '-')}"
        + (" (full, Gen0–2 CPU)" if full else ""),
        "",
        *head_note,
        *(_DL_BUDGET_NOTE if _has_dl_rows(summary) else []),
        *(_FOUNDATION_NOTE if _has_foundation_rows(summary) else []),
        "Primary metric: **VUS-PR** (Paparrizos et al., VLDB 2022). Values are seed"
        " averages; cell shading follows the metric value, row tint and badge follow"
        " the generation. PA-F1 is intentionally not shown (CLAUDE.md §4).",
        "",
        friedman_line,
        "",
        _coverage_line(summary, metric),
        "",
        *([chance_note, ""] if chance_note else []),
        alignment_note,
        "",
        "`fidelity` (see the [model catalog](../models.md)): **simplified** rows measure"
        " this repository's simplified reimplementation, not the original method.",
        "",
        "## Model summary (sorted by "
        + ("source-dataset macro VUS-PR" if full else "normalized rank")
        + ")",
        "",
        summary_html,
        "",
        pivot_title,
        "",
        pivot_html,
        "",
        repro,
    ]
    return "\n".join(lines)


def save_leaderboard(
    results_dir: str | Path,
    out_path: str | Path,
    metric: str = PRIMARY_METRIC,
    profile: str = "lite",
    overlap_file: str | Path | None = None,
    variant_families: bool = True,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        leaderboard_markdown(results_dir, metric, profile, overlap_file, variant_families)
    )
    return out_path
