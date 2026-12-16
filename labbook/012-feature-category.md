# 012: Category without copied feature bullets

- **Date:** 2026-12-16 (trained 4.8 h on one L4, no preemptions; evaluated the same day)
- **Question:** does a category built from the raw data's own structure (Amazon 2018 copies an
  item's `feature` bullets into its `category` list) match or beat 011's item-count taxonomy?
  This is the base of the v5 datasets (013, 014).
- **Hypothesis:** close to 011 (DeepAffinity 0.275, MCV 0.250): both rules remove the item
  identifiers; the exact strip keeps more real browse levels (fewer generic leftovers such as
  `100% Polyester > Imported > Machine Wash`).
- **Config:** `configs/fashion_5core_features_cat.yaml` = 011 + `data.item_features: true`
  (strip copied bullets; taxonomy kept as a safety net) and `model.history_aspects: [brand,
  size, color]` so history events show exactly what 011 showed. Events also store the new
  context aspects (unused here). Data version `v5-featcat`; same split rule as 011, but NOT the same users (see Finding 1).
  Scored on the frozen eval set `fixed20k` (20,000 held-out users, `da-eval-set`).
- **MLflow run:** `fashion-smollm2-135m_v5_featcat_3ep_tok4096`

## Commands

```
C=configs/fashion_5core_features_cat.yaml
da-preprocess-common $C && da-preprocess-train $C && da-preprocess-eval $C
da-cloud push-data $C
da-cloud build
da-cloud train $C --no-evaluate
da-cloud pull fashion-smollm2-135m_v5_featcat_3ep_tok4096
da-evaluate $C checkpoint=checkpoints/fashion-smollm2-135m_v5_featcat_3ep_tok4096/final
da-analyze $C
da-gate $C
da-archive $C
```

## Notes

- Sample of 20,000 metadata records: 70% had bullets copied into `category`; after the strip
  most paths are 4-5 levels (`Women > Shoes > Sandals`, `Men > Watches > Wrist Watches`).
- Context aspects found in that sample: description 97%, material 46%, origin 21%, sole 17%,
  care 15%, closure 5% (rules in `preprocess/sources/item_features.py`).

## Result

Training: 7,685 steps per epoch at 4,096 tokens (011: 7,927; shorter category text packs more
users per batch), 23,055 steps, 4.8 h. Taxonomy: 1,731 distinct paths after the strip (v4 had
181,191 before its taxonomy), 1,374 after the 10-item safety net.

Frozen eval set `fixed20k`, `h24h_w7d`, micro-F1 (gold `<unk>` excluded), eval set id
`c335e561efc7`:

| Model | brand | color | size | mean |
|---|---|---|---|---|
| DeepAffinity | 0.218 | 0.280 | 0.294 | **0.264** |
| MCV | 0.196 | 0.287 | 0.200 | 0.228 |
| PMCV | 0.087 | 0.127 | 0.188 | 0.134 |

Per epoch (DeepAffinity, fixed20k `h24h_w7d`): 0.254 (step 7,685) → 0.264 (15,370) → 0.264
(23,055); abstain 0.205 → 0.233 → 0.233. As in 010, the third epoch adds nothing: 2 epochs
would do for later v5 runs. MCV, PMCV and MRV are the same at every checkpoint (no training).
The ranking of policies is the same at every epoch (`h0_w7d` = `h24h_w7d`, longer horizons
slightly lower, `h24h_w7d_all` lowest).

On its own sampled eval set (10k users) the numbers were the same within 0.002 (DA 0.265, MCV
0.230).

**012 vs 011**

| Comparison | Users | 012 − 011 (95% CI) |
|---|---|---|
| Gate: both models on v5 inputs (011 sees v5 categories it was not trained on) | 18,793 | +0.0052 [+0.0023, +0.0080] → promoted, champion v6 |
| Each model on its own preprocessing, matched rows (`da-analyze compare=`) | 10,656 | −0.0040 [−0.0080, +0.0002] |

The second row is the fair pipeline comparison: **012 is not an improvement over 011**; it is
equal or slightly worse (borderline). The gate's positive delta comes from scoring 011 off its
training distribution. 012 was kept as champion because v5 is the task definition used from now
on (general categories, no item lookups); 013 and 014 are compared against it on identical rows.

## Findings

1. **Eval sets were not comparable across data versions (fixed).** `da-preprocess-eval` drew
   its 10k users with `random.sample`, which picks list positions: one eligible user more or
   less reshuffles most of the sample. 011's and 012's own eval sets shared only 3,645 users.
   Fix: frozen eval set `fixed20k` (`da-eval-set`; per-user hash ranking, same per-user
   cutoffs), used from 012 on. The same flaw sits one level up: `common` picks its 300k users
   with `users.sample(...)`, so v4 and v5 contain partly different users (8,623 of the 20,000
   fixed-set users are not in v4; this also explains v5's 1,193 extra events). 012-014 share
   one loader and therefore identical users.
2. **Removing the remaining category detail costs DeepAffinity little and MCV a lot.** On the
   shared users, DA −0.004, MCV −0.015, all of it brand (MCV brand 0.246 → 0.202). 99.4% of
   targets now fall in categories with 100+ training purchases: the category is a real browse
   level, no longer an item hint.
3. **DeepAffinity's lead over MCV comes entirely from values the user bought before.** On
   repeat values DA 0.680 vs MCV 0.433; on new values MCV is slightly ahead (0.196 vs 0.187;
   color 0.207 vs 0.193, size 0.191 vs 0.169). The model personalises well but uses the
   category weakly (it only enters the linear head as a 64-d embedding).
4. **Copying is weak only for brand.** On repeat targets DA beats PMCV on color (0.766 vs
   0.584) and matches it on size (0.733 vs 0.725), but trails on brand (0.540 vs 0.785).
5. History length does not move the mean (0.264-0.268 across bins); only size improves
   (0.280 → 0.309).

Slices from `da-analyze` on the v5 sampled eval set (numbers on fixed20k agree within 0.01).

## Next

013 (item attributes on history events) and 014 (+ description), both on `fixed20k`, gated
against 012. Then: target category as a query in the text (stronger category use, Finding 3)
and a copy head for brand (Finding 4).
