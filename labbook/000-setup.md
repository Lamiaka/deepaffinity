# 000: Repo setup and smoke test

- **Date:** 2026-12-05
- **Question:** does the full pipeline (prepare, baselines, train, predict) run end to end?
- **Config:** `configs/smoke.yaml` (synthetic shoppers, tiny random Llama, CPU)

## Result

All unit tests and the end-to-end smoke test pass. On synthetic data PMCV beats MCV, as it
should, since synthetic users have stable personal preferences.

## Next steps

- Download Amazon 2018 Clothing data and check aspect coverage (`da-prepare configs/fashion.yaml`).
- First real baselines, then the first DeepAffinity run on MPS.
