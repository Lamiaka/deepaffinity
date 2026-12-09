# 008: One full epoch

- **Date:** prepared 2026-12-09, started 2026-12-09 23:05 on the M4 Pro (about 20 h of training)
- **Question:** does training on every history once (instead of 0.32 epoch) let DeepAffinity
  learn the category signal it missed so far (color collapsed to `black`, brand far below MCV)?
- **Hypothesis:** with a full epoch the category embeddings get trained, so color and brand
  answers become category-specific (many distinct answers instead of 4) and the gap to MCV
  shrinks; size stays ahead of the baselines.
- **Config:** `configs/fashion_5core_rndcutoff_1ep.yaml` = 007 plus `train.epochs: 1.0`
  (about 15.8k steps of 16 histories instead of 5,000), warmup 1,000. Same data version
  `v3-rndcutoff` and eval set as 007. Inherits 007's `gradient_checkpointing: false` and
  user batching (4 histories x 4 accumulation); token batching is 009.
- **MLflow run:** `fashion-smollm2-135m_v3_rndcutoff_1ep`

## Commands

```
# data: already built for 007 (same data version)
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep.yaml
#   interrupted? continue from the last resume point (at most ~1 h lost):
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep.yaml train.resume=true
da-evaluate configs/fashion_5core_rndcutoff_1ep.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff_1ep/final
da-gate configs/fashion_5core_rndcutoff_1ep.yaml       # candidate vs 007 (champion), same eval set
da-archive configs/fashion_5core_rndcutoff_1ep.yaml
```

## Notes

- One change vs 007 (length), so the difference is the effect of training longer.
- Compare loss curves with 007 in MLflow: same data and batch, so 008's first 5,000 steps
  should track 007's (different warmup and LR schedule length aside).
- Time: 15,787 steps x 4.44 s (benchmark b in 007) = about 19.5 h; 007's real speed (4.5 s/step over 6.3 h) gives about 20 h.
- Disk: a bundle every 2,000 steps (about 540 MB each, ~8 in total) plus `resume.pt`
  (about 1.6 GB, deleted when training finishes).

## Result

To run.
