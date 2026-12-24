# Scripts

Operational helper scripts.

- `check_dataset_overlap.py` — finds TSB-AD series that are copies of a standalone entity and writes
  `benchmarks/dataset_overlap.json` (needs all datasets).
- `check_frozen_stretches.py` — lists stretches where a normally moving column repeats one value, and
  how they relate to the labels.
- `make_notebooks.py` — regenerates the learning-track notebooks (ch01–ch10) under
  `notebooks/`.
