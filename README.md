<div align="center">

# TSAD-Forge

### Time-series anomaly detection, benchmarked honestly.

Detectors from 1930s control charts to 2020s foundation models, one evaluation protocol, every number reproducible from a config.

[Leaderboard](https://denny-hwang.github.io/TSAD-Forge/leaderboard/) ·
[Learn (ch01–ch10)](https://denny-hwang.github.io/TSAD-Forge/learn/) ·
[v0.3 results snapshot](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124) ·
[Docs](https://denny-hwang.github.io/TSAD-Forge/) ·
[한국어](README.ko.md)

[![CI](https://github.com/Denny-Hwang/TSAD-Forge/actions/workflows/ci.yml/badge.svg)](https://github.com/Denny-Hwang/TSAD-Forge/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)

</div>

| Detectors | Datasets | Full-profile runs¹ | Evaluated series¹ | Learning track |
| :---: | :---: | :---: | :---: | :---: |
| **40+**, Gen 0–5 | **14** loaders (3 access-restricted) | **19,780**, 0 failed | **457** from 9 source datasets | **10** chapters + notebooks, EN/KO |

<sub>¹ Protocol v0.4, 2026-12-24: Gen 0–2 only, 21 detectors, CPU. Of 854 entities with a defined VUS-PR, 397 TSB-AD copies of standalone entities are left out (a further 667 TSB-AD series from sources without a documented license are not used at all). Definitions and counting rules: [headline numbers](docs/headline-numbers.md).</sub>

## What the numbers say so far

![VUS-PR by detector, Gen 0–2, 457 series in 349 independent units](docs/assets/readme_leaderboard.png)

VUS-PR (macro mean over 9 source datasets; deterministic detectors use 1 seed, IForest 3). **Read this with its limits:**

- **Gen 0–2 only.** Deep-learning, state-space and foundation models are implemented and smoke-tested, but their full-profile run is waiting for a CUDA machine. This chart cannot say whether newer generations beat older ones.
- **Simple detectors lead here.** Sub-KNN (Gen 2, 0.46) is first under every aggregation and when any one dataset is left out. Sub-PCA (Gen 1, 0.41) is second; EWMA, KNN, PCA-T²/SPE and Hotelling T² follow with overlapping bootstrap rank intervals. The rank of most others depends on how results are aggregated: e.g. LOF is 3rd pooled, 7th macro and 11th once the share that random scores would get is removed. The [rank-robustness table](https://denny-hwang.github.io/TSAD-Forge/leaderboard/full/) shows this instead of hiding it.
- **Random scores already get 0.22.** The `chance-adj.` column rescales each series so that random is 0 and perfect is 1; Sub-KNN keeps 0.35 on that scale.
- **Evaluation choices move ranks.** With one score alignment for every detector, Matrix Profile fell from 5th to 17th; the older v0.3 runs gave it a rule of its own ([what changed](docs/headline-numbers.md#from-v03), [methodology](docs/methodology.md#score-alignment)).
- **Rankings are not point-adjusted.** Point-adjusted F1 inflates scores until random output looks state-of-the-art (Kim et al., AAAI 2022); here it exists only behind `--legacy-pa`, with a warning.

## Quickstart

```bash
git clone https://github.com/Denny-Hwang/TSAD-Forge.git && cd TSAD-Forge
pip install -e ".[dev]"
tsad-forge run --model sub_pca --data synthetic
```

Your own data (CSV or parquet, optional `timestamp` and `label` columns; without labels you get scores and a threshold, with labels the full metric set):

```bash
tsad-forge run --model iforest --data path/to/your.csv
```

Apple Silicon: use `uv venv --python 3.11 .venv && uv pip install -e ".[dev,dl]"` instead of `environment.yml` (CUDA only); details and MPS caveats in the [docs home](docs/index.md).

## Where to start

| You are | Start here |
| :--- | :--- |
| **New to TSAD** | [Learning track](docs/learn/index.md): ten chapters (Korean text, English terms) with a notebook each, from control charts to Mamba and foundation models, then evaluation and thresholds |
| **Comparing methods** | [Leaderboard](https://denny-hwang.github.io/TSAD-Forge/leaderboard/), [model catalog](docs/models.md) (what each row measures, reimplementation vs. upstream), [methodology](docs/methodology.md) |
| **Applying to your data** | `tsad-forge run --data your.csv`, then [ch09](docs/learn/ch09_industrial.md) (regimes vs. faults, sparse labels, cold start) |
| **Reproducing or extending** | [v0.3 results snapshot](https://github.com/Denny-Hwang/TSAD-Forge/releases/tag/results-full-cpu-20261124) (`tsad-forge results fetch`), [CONTRIBUTING](CONTRIBUTING.md), [roadmap](docs/roadmap.md) |

## How an experiment runs

1. **Data**: `tsad-forge download <dataset>` fetches public data and records a SHA-256 manifest; eight sources are checked against pinned values, UCR and SMAP/MSL have none yet. Datasets are never committed; access-restricted ones (SWaT, WADI, Yahoo S5) ship an application guide and a loader only.
2. **Detector**: every model implements `fit(train)` and `score(test)` and returns a continuous anomaly score. Thresholding is a separate step (conformal by default, SPOT/DSPOT, quantile).
3. **Run**: a config fixes seeds and hyperparameters; each run records a `config_hash`, the commit, runtime and memory, and stores the raw scores so metrics can be recomputed.
4. **Evaluate**: primary metric VUS-PR; also VUS-ROC, AUC-PR/ROC, affiliation-F1, range-F1, event-F1 and standard F1. Metric implementations are checked against the TSB-AD reference.
5. **Read**: the leaderboard states its aggregation, shows a bootstrap interval and rank spread, and keeps TSB-AD as a separate protocol track.

## Generations

| Gen | Era | Examples |
| :--- | :--- | :--- |
| 1 Statistical | 1930s–2000s | CUSUM, EWMA, Hotelling T², PCA-T²/SPE, Sub-PCA, STL residual |
| 2 Classical ML | 2000–2016 | LOF, OC-SVM, IForest, KNN, Sub-KNN, Matrix Profile |
| 3 Deep recon/forecast | 2015–2020 | AE, LSTM-AD, VAE (Donut), DAGMM, OmniAnomaly, USAD |
| 4 Graph / Transformer | 2020–2023 | GDN, MTAD-GAT, Anomaly Transformer, TranAD, DCdetector, TimesNet |
| 5 SSM / foundation | 2023– | MambaTSAD (faithful and fixed variants), MOMENT, Chronos, TimesFM |

## Principles

- **Evaluation first.** VUS-PR is the headline metric; benchmark flaws (Wu & Keogh, TKDE 2021) are documented in each dataset card, not hidden.
- **Simple baselines are respected.** They stay on the leaderboard and win where they win (TSB-AD, NeurIPS 2024).
- **Count once, and only licensed sources.** A series evaluated through two datasets is weighted once, and a source whose license is not documented here is left out until it is verified; see the methodology.
- **License hygiene.** Only MIT, BSD or Apache-2.0 code is vendored; everything else is a dependency or a paper-based reimplementation, recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **No claim without its context.** A performance statement names the metric, dataset and number of seeds; "SOTA" requires a leaderboard row.

## Known limits

Gen 3–5 full-profile results are pending (GPU). Reimplemented models differ from their papers in documented ways ([fidelity levels](docs/models.md)). The TSB-AD overlap count is a lower bound (exact value matches only). The license gate keeps only TSB-AD sources whose terms are documented in this repository; Yahoo S5, SWaT and other TSB-AD sources are excluded until verified, so the benchmark is smaller than the TSB-AD archive. A few standalone datasets have loosely worded terms (UCR "free for research", NAB and SKAB data); they were reviewed as low-risk, are kept, and are listed in THIRD_PARTY_NOTICES.

## Contributing, citing, license

Contributions are welcome: see [CONTRIBUTING](CONTRIBUTING.md) for the model and dataset checklists and the list of wanted work. Cite via [CITATION.cff](CITATION.cff). Code is Apache-2.0 ([LICENSE](LICENSE)); third-party code and data terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
