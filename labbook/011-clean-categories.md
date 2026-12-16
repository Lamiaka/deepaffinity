# 011: Clean category paths

- **Date:** prepared 2026-12-14; trained on a Spot L4 (5.3 h processing time); evaluated 2026-12-16
- **Question:** is MCV's lead over DeepAffinity (0.366 vs 0.287 in 010) real, or an artifact of
  Amazon 2018 category paths that end in product bullet points? And does DeepAffinity itself
  change when categories are a real taxonomy?
- **Hypothesis:** MCV drops to ~0.25 (refit on cleaned paths in the 010 error analysis: 0.249);
  DeepAffinity holds or gains a little (>= 0.287): histories get ~28% shorter (category text
  190 → 78 characters per event, so fewer truncated users) and the category embedding is shared
  across items instead of being nearly one per product.
- **Config:** `configs/fashion_5core_cleancat_3ep_tok4096.yaml` = 010 plus
  `data.category_min_items: 10` (new data version `v4-cleancat`; same users, split, cutoffs and
  eval users as v3-rndcutoff). Bundles per epoch (`train.save_every: epoch`).
- **MLflow run:** `fashion-smollm2-135m_v4_cleancat_3ep_tok4096` (imported by `da-cloud pull`)

## Commands

```
da-preprocess-common configs/fashion_5core_cleancat_3ep_tok4096.yaml
da-preprocess-train  configs/fashion_5core_cleancat_3ep_tok4096.yaml
da-preprocess-eval   configs/fashion_5core_cleancat_3ep_tok4096.yaml
da-cloud push-data   configs/fashion_5core_cleancat_3ep_tok4096.yaml
da-cloud build                                   # code changed: taxonomy, save_every=epoch
da-cloud train configs/fashion_5core_cleancat_3ep_tok4096.yaml --no-evaluate
da-cloud pull fashion-smollm2-135m_v4_cleancat_3ep_tok4096
# per-epoch bundles (names depend on steps per epoch: ls checkpoints/<run>/) + final:
da-evaluate configs/fashion_5core_cleancat_3ep_tok4096.yaml checkpoint=checkpoints/fashion-smollm2-135m_v4_cleancat_3ep_tok4096/final
da-analyze  configs/fashion_5core_cleancat_3ep_tok4096.yaml
da-gate     configs/fashion_5core_cleancat_3ep_tok4096.yaml   # vs 010 (champion v4) on the v4 eval set
da-archive  configs/fashion_5core_cleancat_3ep_tok4096.yaml
```

## Notes

- Taxonomy rule: keep a path prefix if >= 10 distinct item titles were bought under it by
  training users before the training limit; cut every category (history and target) to its
  longest kept prefix; the first level is always kept. Learnt in `da-preprocess-common`, saved
  as `common/taxonomy.json`, copied into `labels.json` so every bundle (and the Predictor)
  cuts request categories the same way. On v3-rndcutoff events: 181,191 distinct paths →
  5,584; 6,097 kept prefixes. Counting items, not purchases, matters: with "≥ 100 purchases"
  1,774 kept paths still ended in bullet points (best sellers' bullets).
- Gate: 010 is scored on the v4 eval set too (its label space has no taxonomy, so it sees the
  cleaned paths as given; its category lookup backs off to known ancestors). The comparison is
  fair for the models; baselines change because the categories change.
- `MCV` on v4 is the reference the paper intends (category-level popularity, not item lookup).

## Result

`h24h_w7d`, micro-F1, eval set `0e986342b483` (v4-cleancat: same users, cutoffs and targets as
v3-rndcutoff, cleaned categories):

| Model | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | 0.248 | 0.198 | 0.303 | 0.250 |
| PMCV | 0.095 | 0.195 | 0.126 | 0.138 |
| MRV | 0.096 | 0.194 | 0.121 | 0.137 |
| **DeepAffinity 011 (final)** | **0.241** | **0.296** | **0.288** | **0.275** |
| DeepAffinity 011, abstain | 0.226 | 0.297 | 0.192 | 0.238 |
| DeepAffinity 010 on this eval set (gate) | | | | 0.268 |

- **DeepAffinity − MCV: +0.025, 95% CI [+0.019, +0.031]** (paired bootstrap over 9,369 users).
- **Gate:** promoted over 010 on this eval set (+0.0065, 95% CI [+0.002, +0.011]): champion v5
  of `deepaffinity-fashion_5core-rndcutoff`. Archived in
  `results/2026-12-16_fashion-smollm2-135m_v4_cleancat_3ep_tok4096/`.
- **Taxonomy:** 181,191 distinct paths → 5,584 (6,097 kept prefixes).
- **Training:** 7,927 steps per epoch (010: 10,513; ~8 histories per micro-batch instead of 6),
  23,781 steps in total, 5.3 h processing time (010: 6.7 h), final train loss 2.79. Users
  truncated at 1,024 tokens: 16,521 of 253,754 (6.5%; v3: 18.1%).
- Per-epoch bundles: `step-7927`, `step-15854` (evaluations pending).

### Findings

1. **Hypothesis confirmed for MCV** (0.366 → 0.250, as the refit predicted). On a clean taxonomy
   DeepAffinity beats the strongest heuristic by a clear, significant margin, which is the
   paper's claim. Size carries it (0.296 vs 0.198); brand (0.241 vs 0.248) and color (0.288 vs
   0.303) are close but still slightly behind MCV.
2. **DeepAffinity's own 0.287 in 010 was partly the same leak.** Matching 010 and 011 on the same
   targets: brand on targets whose path had bullet points 0.292 → 0.224 (n 2,093), on targets
   whose path was already clean 0.260 → 0.251 (n 3,595); color and size within ±0.008. The
   honest number is 0.275, and it beats 010 evaluated on clean categories (0.268).
3. **Repeats:** brand repeats improved (0.488 → 0.558) but PMCV still gets 0.81 there; new
   brands fell (0.258 → 0.221, the lookup that is gone). A copy mechanism remains the lever.
4. **What is comparable.** v3 and v4 share the scored rows exactly (same users, cutoffs, targets
   and gold values; 19,078 rows matched one to one); only the category text given as input
   differs. So (a) DeepAffinity 011 vs the baselines on v4 is the clean scientific comparison;
   (b) 010 on v3 vs 011 on v4, row by row, measures how much the leaky input was worth, not
   which model is better; (c) the gate (010 vs 011, both on v4) is the decision for the task we
   now use, but 010 sees categories unlike its training data there, so it is not a pure model
   comparison either. 0.287 (010, v3) and 0.275 (011, v4) are scores on different tasks.
5. **Shorter histories:** 25% fewer steps per epoch and a third of the truncation, for the same
   data, so cleaning also made training ~22% cheaper.
