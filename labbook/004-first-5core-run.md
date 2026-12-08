# 004: First DeepAffinity run on the Clothing 5-core data

- **Date:** 2026-12-07 (night) to 2026-12-08
- **Question:** does DeepAffinity beat the MCV / PMCV / MRV heuristics on Amazon?
- **Hypothesis:** as in the paper, the model beats the personal heuristics on every aspect.
- **Config:** `configs/fashion_5core.yaml` + `model.gradient_checkpointing=true
  train.micro_batch_size=4 train.grad_accum=4 train.max_steps=5000 train.warmup_steps=250
  train.save_every=1000` (temporal split at 2018-07-01, 1,024 tokens)
- **MLflow run:** `fashion5-smollm2-135m`; evidence in `results/2026-12-08_fashion5-smollm2-135m/`

## Result

- Training: 279,196 users, 3,969,487 labels (19% `<unk>`), vocabularies of 4,220 brands,
  1,547 sizes, 2,465 colors. 5,000 steps x 16 histories in 8.5 h on an M4 Pro (about 6
  s/step). Loss 5.5 to 4.3, mostly in the first 3,000 steps.
- Micro-F1, paper setting `h24h_w7d` (about 100 examples per aspect), committing variant:

| Model | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | 0.388 | 0.182 | 0.266 | 0.279 |
| PMCV | 0.033 | 0.129 | 0.093 | 0.085 |
| MRV | 0.022 | 0.094 | 0.121 | 0.079 |
| DeepAffinity | 0.136 | 0.200 | 0.218 | 0.185 |

Same picture on every policy in the grid (full table in `results/README.md`).

## Learnings

- Size is personal and DeepAffinity wins it. Brand and color follow the category on Amazon:
  users rarely re-buy a brand (PMCV brand 0.03), and popular items dominate fine categories,
  so the popularity baseline MCV is very strong. The hypothesis holds against the personal
  heuristics but not against MCV.
- The run covered only about 0.29 of an epoch, so the 10,000 category embeddings are
  under-trained.
- About 100 examples per aspect gives roughly +/-0.09 on F1: the eval set is too small.
- Engineering: turning off gradient checkpointing at micro-batch 8 swapped (39 s/step) then
  ran out of MPS memory; micro-batch 4 x accumulation 4 with checkpointing is stable.

## Next steps

- Value normalisation (006), 10k eval users, validation loss, a longer run at 512 tokens.
