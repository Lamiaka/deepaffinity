# 003: Switchable split (temporal | random cutoff) and an explicit `<unk>` label

- **Date:** 2026-12-07
- **Question:** can evaluation avoid one hard-coded date, hold out users never seen in
  training, and let the model say "none of the values I know"?
- **Config:** `data.split.mode` in `configs/base.yaml`; checked on `configs/fashion_check.yaml`

## Design

- `temporal`: the paper's single global cutoff (`data.split_ts`).
- `random_cutoff`: 10% of users held out by a seeded SHA-256 hash of the user id (stable under
  re-ordering), each with a seeded random cutoff among their purchase times; optional
  `max_cutoff_ts`. Stages assert that no evaluation user is trained on.
- Eval users and cutoffs are drawn once (`eval/users.parquet`) and shared by every policy.
- Every aspect vocabulary starts with `<unk>`. Rare or unseen values map to it in training;
  eval gold values outside the frozen training vocabulary are kept as `<unk>`. Predicting
  `<unk>` counts as abstaining; the main F1 excludes gold `<unk>`, and `gold_unk_rate` and
  `f1_incl_unk` are reported.

## Result

Pipeline runs end to end in random-cutoff mode on the small file (19 training users, 47
labels, `<unk>` rate 0.32; 2 eval users). 41 tests pass, including disjoint train and eval
users.

## Learnings

- `<unk>` as a class needs a decision rule at prediction time: see 005.

## Next steps

- Use the temporal split for the paper comparison (004); random cutoff for later ablations.
