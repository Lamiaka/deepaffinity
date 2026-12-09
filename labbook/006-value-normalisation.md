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
- Color scores of the two models are identical because both models answer **black** for 98% of
  color queries (see the deep-dive below); the v1 → v2 mapping itself is fine.

## Deep-dive: brand and color (2026-12-09)

Per-example comparison of both models on the v2 eval set (`da-evaluate` now writes
`predictions.parquet`; files in `outputs/diag/{006,004-v2}/`).

**Color is flat because the color head has collapsed to the global majority.** Both models
predict `black` for 98% of color queries (4 distinct answers; gold has 194 values, black is
21% of them). 97-99% of answers are identical between the models, so normalisation cannot move
the score: F1 ≈ share of black in the gold. MCV, which predicts the top color *per category*
(50 distinct answers), scores 0.254 vs 0.209 on `h24h_any`; where they differ, MCV is right 41
times and DeepAffinity 17.

**The brand drop is noise.** The models disagree on half the brand answers, but on `h24h_w7d`
the net difference is 2 examples (old right 3 times where new is wrong, new right once), and
on the larger `h24h_any` set they are equal (0.123 vs 0.125, 21 vs 22 wins). DeepAffinity
predicts a small set of popular brands (`amazon collection`, `merrell`, `dream pairs`, ...) and
agrees with MCV only 32% of the time; MCV is right 179 times where they differ, DeepAffinity 22.

**Size** shows the opposite: 70% of answers changed, the new model wins 104 vs 55.

**Reading:** for brand and color the model has not learnt the category signal, which MCV gets
for free from counting. Likely causes: (1) under-training, about 0.29 of an epoch, so most of the
10,000 category embeddings are barely updated; (2) `<unk>` is a training label, and for color it
is the most frequent one (about 42% of targets), so the head learns "unk, else black".

## Next steps

- Train longer (more of an epoch) and compare color/brand diversity of the answers.
- Test excluding `<unk>` targets from the loss (the paper drops rare values instead of
  training on them), or down-weighting them.
- Watch "distinct answers per aspect" as a collapse check in evaluation.
- 007: same data + random-cutoff split; new data versions use normalizer v3.
