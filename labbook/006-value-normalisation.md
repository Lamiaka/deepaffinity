# 006: Canonical aspect values (normalizer v2)

- **Date:** 2026-12-08 (training overnight)
- **Question:** does merging spellings of the same value (xl = x-large, gray = grey,
  "8 b(m) us" = 8, "black suede" = black) improve DeepAffinity?
- **Hypothesis:** fewer split classes and fewer rare spellings falling into `<unk>` raise size
  and color F1; brand barely changes.
- **Config:** `configs/fashion_5core_norm.yaml`, identical to 004 except
  `data.normalizer: v2` (own data folder `v1-norm`)
- **MLflow run:** `fashion-smollm2-135m_norm`

## Design

Per-aspect canonical forms in `features/normalize.py` (`canonical_value`): letter sizes and
their spellings, parentheticals dropped, standard-width US shoe sizes to the number, wide
shoes kept apart, qualifiers kept (`xl tall`), plus sizes kept apart (`2x` != `xxl`); colors
drop material words, dedupe `black/black`, merge multicolor spellings; brands get punctuation
cleanup. The normalizer is stored in `labels.json`, so v1 bundles keep cleaning inputs the v1
way. On the 004 vocabularies the rules merge size 1,546 to 1,275 values and color 2,464 to
2,246.

## Evaluation plan

Both models on the same v2 eval set: the new checkpoint, and the 004 checkpoint with its
answers mapped to v2 values (`run_name=fashion5-v1-on-norm-eval`).

## Result

Pending.
