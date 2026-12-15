# 011: Clean category paths

- **Date:** prepared 2026-12-14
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

To run.
