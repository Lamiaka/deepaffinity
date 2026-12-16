# 012: Category without copied feature bullets

- **Date:** prepared 2026-12-16
- **Question:** does a category built from the raw data's own structure (Amazon 2018 copies an
  item's `feature` bullets into its `category` list) match or beat 011's item-count taxonomy?
  This is the base of the v5 datasets (013, 014).
- **Hypothesis:** close to 011 (DeepAffinity 0.275, MCV 0.250): both rules remove the item
  identifiers; the exact strip keeps more real browse levels (fewer generic leftovers such as
  `100% Polyester > Imported > Machine Wash`).
- **Config:** `configs/fashion_5core_features_cat.yaml` = 011 + `data.item_features: true`
  (strip copied bullets; taxonomy kept as a safety net) and `model.history_aspects: [brand,
  size, color]` so history events show exactly what 011 showed. Events also store the new
  context aspects (unused here). Data version `v5-featcat`; same users, split and eval rows.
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

To run.
