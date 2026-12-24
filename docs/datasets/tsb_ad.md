# TSB-AD-U / TSB-AD-M

**What is this data?** A mega-benchmark: 1,070 univariate and 200 multivariate series curated and relabeled from 40 public datasets (web traffic, medicine, industry, ...) by the TSB-AD project, with a fixed train/test protocol. The closest thing TSAD has to a *standardized exam*.

- **Source**: TheDatumOrg/TSB-AD (Liu & Paparrizos, NeurIPS 2024)
- **Contents**: 1070 univariate (U) / 200 multivariate (M) series curated from 40
  datasets. Train length is encoded in the filename: `..._tr_<N>_1st_<firstAnomaly>.csv`
- **License**: Apache-2.0
- **Download**: `tsad-forge download tsb_ad_u` / `tsb_ad_m`
  (hosted at https://www.thedatum.org/datasets/ — behind restrictive firewalls,
  download manually and unzip under `data/tsb_ad_u/`)
- **Loader**: `load_tsb_ad(filename="...", variant="u")`

## Reference protocol

This repository adopts the TSB-AD evaluation protocol (official train/test splits,
VUS-PR as primary metric) as its reference standard. The metric implementations in M2
are verified for numerical agreement against the official TSB-AD implementation.

## Overlap with standalone datasets

TSB-AD is curated from datasets this repository also loads on their own. By value-level
comparison, 369 of the 1,070 series are exact copies of standalone entities (UCR, SMD, NAB,
SMAP, MSL, MGAB), under TSB-AD's own train/test split. The primary leaderboard keeps the
standalone copy and reports TSB-AD as a separate track — see
[methodology](../methodology.md#counting-once). The count is under review: 27 more series look like
copies ([headline numbers](../headline-numbers.md#under-review)).

**License gate.** The TSB-AD repository is Apache-2.0, but the datasets it curates have their own
terms, and the archive ships Yahoo S5 (259 series) and SWaT samples that are access-restricted as
standalone datasets. Only series whose source dataset has a license documented in this repository
(UCR, SMD, NAB, SMAP, MSL, MGAB, PSM) are used in the leaderboards; all other sources are
excluded until verified (667 of the 1,521 evaluated entities). TSB-AD results here are therefore a
subset and not comparable with the TSB-AD paper.
