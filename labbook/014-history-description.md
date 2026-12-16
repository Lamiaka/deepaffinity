# 014: Short item description on history events

- **Date:** prepared 2026-12-16
- **Question:** does free text about past purchases (remaining feature bullets or the first
  description line, at most 100 characters) add anything on top of the structured attributes?
- **Hypothesis:** little or nothing: titles already carry most free text, and descriptions are
  noisy (size charts, marketing). It costs ~25 tokens per event.
- **Config:** `configs/fashion_5core_features_desc.yaml` = 013 + `description` in
  `model.history_aspects`. Data version `v5-featdesc`.
- **MLflow run:** `fashion-smollm2-135m_v5_featdesc_3ep_tok4096`

## Commands

As 012 with `C=configs/fashion_5core_features_desc.yaml` and this run name; gate against the
013 model.

## Result

To run.
