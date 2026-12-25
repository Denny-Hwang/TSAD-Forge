# Scripts

Operational helper scripts.

- `check_dataset_overlap.py` — finds TSB-AD series that are copies of a standalone entity and writes
  `benchmarks/dataset_overlap.json` (needs all datasets).
- `check_frozen_stretches.py` — lists stretches where a normally moving column repeats one value, and
  how they relate to the labels.
- `score_multiverse.py`, `rank_sensitivity.py` — score stored raw scores under 3,360 evaluation
  settings and report which ranking conclusions hold (`docs/rank-sensitivity.md`).
- `detect_sensitivity.py` — how far each detector's `detect` list moves with the training window and
  with the random seed (table in `docs/detect.md`).
- `make_notebooks.py` — regenerates the learning-track notebooks (ch01–ch10) under
  `notebooks/`.
