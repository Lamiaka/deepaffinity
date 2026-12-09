# 006: Canonical aspect values (normalizer v2)

- **Date:** 2026-12-08 (training overnight)
- **Question:** does merging spellings of the same value (xl = x-large, gray = grey,
  "8 b(m) us" = 8, "black suede" = black) improve DeepAffinity?
- **Hypothesis:** fewer split classes and fewer rare spellings falling into `<unk>` raise size
  and color F1; brand barely changes.
- **Config:** `configs/fashion_5core_norm.yaml`, identical to 004 except
  `data.normalizer: v2` (own data folder `v1-norm`)
- **MLflow run:** `fashion-smollm2-135m_norm` (`6a919de0...`), git `f9d1720`, registry
  `deepaffinity-fashion_5core` v1 (`champion`). Evidence: `results/2026-12-09_fashion-smollm2-135m_norm/`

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
answers mapped to v2 values. Done by `da-gate ... champion=checkpoints/fashion5-smollm2-135m/final`.

## Result

DeepAffinity on the same v2 eval set, run 004 → run 006 (brand / size / color, mean):

| Policy | 004 | 006 |
|---|---|---|
| `h24h_w7d` | 0.151 / 0.151 / 0.182, 0.161 | 0.129 / **0.236** / 0.182, **0.182** |
| `h24h_any` | 0.125 / 0.166 / 0.209, 0.167 | 0.123 / **0.237** / 0.209, **0.190** |
| `h30d_w30d` | 0.131 / 0.161 / 0.225, 0.173 | 0.117 / **0.246** / 0.225, **0.196** |

Gate: promote (+0.021 on `h24h_w7d`). MCV still leads on mean (0.265) through brand and color.
Full tables: `results/README.md`. Training took about 10 h (7 s/step vs 6 for 004).

## Learnings

- Hypothesis half right: size improves a lot (+0.07 to +0.09), color does not move at all.
- Brand is slightly lower (0.15 → 0.13 on ~93 examples), within noise.
- Comparing each run on its own eval set hid the gain (0.185 vs 0.182): the normaliser changes
  the eval set too. Always compare on one eval set (the gate does).
- Color scores of the two models are identical to three decimals on all three policies, which
  is unusual: check that 004's color answers are mapped to v2 values correctly.

## Next steps

- Check the color mapping and where color predictions differ (open question above).
- 007: same data + random-cutoff split; new data versions use normalizer v3.
