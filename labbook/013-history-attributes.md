# 013: Item attributes on history events

- **Date:** prepared 2026-12-16
- **Question:** do item attributes of past purchases (material, sole, closure, care, origin)
  help predict brand, size and color?
- **Hypothesis:** small gain, mostly for brand and color (material and style preferences
  correlate with brands); size unchanged. Histories get longer, so slightly more truncation.
- **Config:** `configs/fashion_5core_features_ctx.yaml` = 012 + those five aspects in
  `model.history_aspects`. The target still gets only its category; targets stay brand,
  size, color. Data version `v5-featctx` (own training shards, same events and eval rows).
- **MLflow run:** `fashion-smollm2-135m_v5_featctx_3ep_tok4096`

## Commands

As 012 with `C=configs/fashion_5core_features_ctx.yaml` and this run name; gate against the
012 model.

## Result

To run.
