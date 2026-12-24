# Leaderboard

The primary metric is **VUS-PR** (Paparrizos et al., VLDB 2022). PA-F1 is not shown by
default (see [ch07](../learn/ch07_evaluation.md) for why). The `config_hash` of every
row can be resolved back to its full configuration in `benchmarks/results/*.json`.

- Current numbers: **[lite leaderboard table](lite.md)** (auto-generated from the lite profile) and **[full leaderboard table](full.md)** (Gen0–2 on CPU, full profile)
- The charts below are auto-generated from the results parquet by `tsad-forge viz`.

!!! warning "Gen3–4 numbers are under-trained DL"
    The Gen3–4 rows and boxes come from `configs/lite_dl.yaml`, a CPU smoke budget
    (3–5 epochs, window 32, no early stopping or tuning), run on the same 21 entities as
    the Gen0–2 `configs/lite.yaml` profile. They understate what these models can do:
    a Gen1–2 method beating them here is **not** a verdict on the generation. The
    equal-budget profile is `configs/lite_dl_gpu.yaml` ([methodology](../methodology.md)).

## Performance by generation — does newer mean better?

<iframe src="../assets/charts/generation_evolution.html" width="100%" height="520" frameborder="0"></iframe>

## Leaderboard table (metric selector)

<iframe src="../assets/charts/leaderboard_table.html" width="100%" height="620" frameborder="0"></iframe>

## Model × dataset heatmap (VUS-PR)

<iframe src="../assets/charts/heatmap.html" width="100%" height="560" frameborder="0"></iframe>

## Critical difference diagram

<iframe src="../assets/charts/critical_difference.html" width="100%" height="560" frameborder="0"></iframe>

## Performance vs cost

<iframe src="../assets/charts/perf_vs_cost.html" width="100%" height="520" frameborder="0"></iframe>

## Metric divergence — evidence of PA inflation

<iframe src="../assets/charts/metric_divergence.html" width="100%" height="520" frameborder="0"></iframe>

## Case viewer

<iframe src="../assets/charts/case_viewer.html" width="100%" height="520" frameborder="0"></iframe>

## Dataset statistics

<iframe src="../assets/charts/dataset_cards.html" width="100%" height="520" frameborder="0"></iframe>

---

## Full benchmark — Gen0–2 (CPU)

Source: protocol v0.4 runs of 2026-12-24 (commit `216f98b`)
— 21 models × 11 datasets, 19,778 runs, 2 failures. 457 series are evaluated after leaving out 397 TSB-AD copies of standalone entities, so each series is counted once; TSB-AD series from sources without a documented license (667 in the local run) are not used ([definitions](../headline-numbers.md)). **Table and rank-robustness: [full leaderboard](full.md).**

!!! warning "Gen0–2 only — no verdict on generations"
    The charts below contain no Gen3–5 rows (deep learning, SSM, foundation models wait for the
    GPU run). The "Performance by generation" chart therefore shows Gen0–2 only; it cannot answer
    whether newer generations beat older ones. Pooled means are dominated by the datasets with
    the most entities (UCR) — see the dataset-macro column in the table.

### Performance by generation

<iframe src="../assets/charts_full/generation_evolution.html" width="100%" height="520" frameborder="0"></iframe>

### Leaderboard table (metric selector)

<iframe src="../assets/charts_full/leaderboard_table.html" width="100%" height="620" frameborder="0"></iframe>

### Model × dataset heatmap (VUS-PR)

<iframe src="../assets/charts_full/heatmap.html" width="100%" height="560" frameborder="0"></iframe>

### Critical difference diagram

<iframe src="../assets/charts_full/critical_difference.html" width="100%" height="560" frameborder="0"></iframe>

### Performance vs cost

<iframe src="../assets/charts_full/perf_vs_cost.html" width="100%" height="520" frameborder="0"></iframe>

!!! note "The charts below still show the v0.3 runs"
    They need raw scores, which exist publicly only in the v0.3 snapshot
    [`results-full-cpu-20261124`](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124).

### Metric divergence — evidence of PA inflation

<iframe src="../assets/charts_full/metric_divergence.html" width="100%" height="520" frameborder="0"></iframe>

### Case viewer

<iframe src="../assets/charts_full/case_viewer.html" width="100%" height="520" frameborder="0"></iframe>

### Dataset statistics

<iframe src="../assets/charts_full/dataset_cards.html" width="100%" height="520" frameborder="0"></iframe>

### Failure modes

Which anomalies each detector misses, how late it fires, and how often it alarms where nothing
happened, at each run's threshold (seed 0).

<iframe src="../assets/charts_full/failure_modes.html" width="100%" height="700" frameborder="0"></iframe>
