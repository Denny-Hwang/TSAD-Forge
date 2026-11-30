## What changed and why

<!-- One or two sentences. Link the issue / proposal if there is one. -->

## Kind of change

- [ ] New model (Gen 1-5 / online)
- [ ] New dataset / loader
- [ ] Metric, thresholding or protocol change
- [ ] Benchmark results / leaderboard regeneration
- [ ] Docs only
- [ ] Bugfix / chore

## Checklist (see CONTRIBUTING.md for the full model and dataset lists)

- [ ] `pytest`, `ruff check .`, `black --check .` pass locally
- [ ] No dataset files committed (`python scripts/check_data_files.py --staged`); any allowlist change is explained below
- [ ] Upstream licenses were read from the actual LICENSE file; `THIRD_PARTY_NOTICES.md` updated if code or data was introduced
- [ ] Any performance claim names the **metric, dataset and number of seeds**; no "SOTA" without a leaderboard row
- [ ] Docs pages have an English and a Korean twin (`scripts/check_i18n_parity.py`)
- [ ] Results were produced from a config (seeds fixed, `config_hash` recorded), not edited by hand

## Evidence

<!-- Paste the command you ran and the relevant output / table. For benchmark changes: which profile,
     which snapshot or results directory, and what changed in the ranking (if anything). -->

## Known limits

<!-- What this change does NOT show. E.g. "Gen0-2 only", "single seed", "CPU only". -->
