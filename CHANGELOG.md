# Changelog

## 2026-04-18

Initial public bundle.

Included in this release:

- English repository homepage
- Chinese companion README
- environment snapshot
- curated reports under `docs/`
- raw evaluation artifacts under `raw_results/`
- script snapshots used during the evaluation
- upstream reference files under `references/`
- repository metadata files:
  - `LICENSE`
  - `THIRD_PARTY.md`
  - `CITATION.cff`
  - `CONTRIBUTING.md`

Evaluation conclusion at release time:

- DFlash was integrated successfully
- measurable speedups were observed
- the tested candidates `spec=6`, `spec=8`, and `spec=15` did not pass the final quality-first production-default gate
- the main remaining blocker was long-code stability under default sampling
