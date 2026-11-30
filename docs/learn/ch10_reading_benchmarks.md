# ch10 — How to Read the Benchmark

> Companion notebook: `notebooks/ch10_reading_benchmarks.ipynb`

## Reading order

0. **Check what the page contains.** Which profile (lite or full), which generations, how many
   entities and from which sources — see [headline numbers](../headline-numbers.md). The full
   page currently has Gen 0–2 only; it says nothing about newer generations.
1. **The rank-robustness table before any rank.** A position is only meaningful with its
   aggregation: pooled, macro over source datasets, normalized rank, leave-one-dataset-out and a
   bootstrap interval. A model whose rank moves a lot is not ordered by these data. (Notebook:
   the same results ranked three ways.)
2. **The critical-difference diagram**: if two models' mean ranks differ by less than the CD,
   they are statistically indistinguishable — "first place" is meaningless inside that band.
3. **The performance-vs-cost scatter**: would you pay 100× the runtime for +0.02 VUS-PR? That is
   the deployment question.
4. **The metric-divergence chart**: models far above the diagonal are models that merely
   *graze* events.
5. **The failure-modes chart**: which anomalies a detector misses (point / short / long),
   how late it fires, how often it alarms where nothing happened, at its run's threshold.
6. **The generation-evolution chart last, and only with its caveat.** It answers "does newer
   mean better?" only if every generation is present with a comparable training budget. In the
   current published snapshot Gen 3–5 are absent (full) or under-trained (lite DL), so it
   cannot answer the question yet.

## The honest limitations of these results

- The full snapshot is Gen 0–2 on CPU. Gen 3–5 wait for a GPU run.
- The lite profile is a subset, and its DL configs are a CPU smoke budget (few epochs, no
  tuning) — they understate those models, and nothing was tuned in their favor against Gen 1–2
  either.
- **Counting rules shape the ranking.** The primary aggregate counts each series once and
  uses only data with a documented license ([methodology](../methodology.md#counting-once));
  TSB-AD overlaps several standalone datasets, and most of its sources are excluded until their
  licenses are verified, so numbers here are not comparable with the TSB-AD paper's.
- **Labels are not ground truth.** Moving event boundaries by ±100 samples reorders mid-table
  detectors (rank correlation 0.88 for VUS-PR, 0.78 for AUC-PR on 60 UCR series); compare scores
  only under the same labels.
- Synthetic-data results depend on the injector design — read them separately from
  real-data results.
- Numbers from PA-F1-based prior papers are **not comparable** with this leaderboard (ch07).

## Reproduction commands

Each leaderboard row's `config_hash` resolves to the full configuration in the results
JSON (`benchmarks/results/*.json`). At the same commit:

```bash
python benchmarks/run_all.py --profile configs/lite.yaml      # Gen0-2
python benchmarks/run_all.py --profile configs/lite_dl.yaml   # Gen3-4
python benchmarks/run_all.py --profile configs/mamba_compare.yaml  # Gen5 comparison
python benchmarks/run_all.py --profile configs/lite_dl_gpu.yaml  # Gen3-5, real training budget (GPU)
tsad-forge viz                                                 # regenerate charts + leaderboard
```

On a workstation or server, the full matrix runs every locally downloaded entity.
Non-torch models run in parallel worker processes (`--jobs`), torch models share
the GPU sequentially, every run is isolated with a timeout, and failures
(`timeout`, `oom`, `score_health`, `crashed`, `error`) are written to
`<results_dir>/failures/` instead of stopping the matrix. Re-running the same
command resumes.

```bash
python benchmarks/run_all.py --profile configs/full.yaml --dry-run   # plan + status
python benchmarks/run_all.py --profile configs/full.yaml --jobs 6 --timeout 7200
python benchmarks/run_all.py --profile configs/full.yaml --datasets smd --models iforest,lof
```

Large results (`benchmarks/results_*`, HPO trials) are not committed. A finished run is
published as an immutable, checksummed **snapshot** attached to a GitHub Release, and
anyone can fetch it and regenerate the charts from it:

```bash
tsad-forge results pack --results-dir benchmarks/results_full --name full-cpu-YYYYMMDD --with-scores --license-gate
gh release upload results-full-cpu-YYYYMMDD dist/snapshots/full-cpu-YYYYMMDD/*
tsad-forge results fetch --base-url https://github.com/Denny-Hwang/TSAD-Forge/releases/download/results-full-cpu-20261124 --dest benchmarks/results_full
tsad-forge viz --results-dir benchmarks/results_full
```

With `--with-scores`, the raw scores are split into parts named `scores-000.zip`, `scores-001.zip`, and so on.
GitHub Release assets must be under 2 GiB, so each part is at most 1800 MiB
(change it with `--part-size-mb`). `gh release upload` uploads every part, and `fetch` downloads them all,
checks each against the manifest, then unpacks them into one `scores/` directory.

Further commands that back the rules above:

```bash
python benchmarks/run_all.py --profile configs/mini.yaml          # 30-second smoke of the whole pipeline
python benchmarks/run_all.py --profile configs/open.yaml --dry-run  # only data anyone can download
tsad-forge results rescore --results-dir benchmarks/results_full   # stored scores reproduce stored metrics?
python scripts/check_dataset_overlap.py                            # which TSB-AD series are copies?
python scripts/label_sensitivity.py --results-dir benchmarks/results_full  # ranking vs label shifts
tsad-forge viz --profile full --overlap-file benchmarks/dataset_overlap.json --results-dir benchmarks/results_full
```

## Bibliography (complete)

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
