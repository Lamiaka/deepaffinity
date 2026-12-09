# 009: Fixed-token batching

- **Date:** prepared 2026-12-09 (about 13 h of training), after 008
- **Question:** does filling micro-batches by tokens (similar-length histories, almost no
  padding) instead of by a fixed number of random histories change model quality, or only speed?
- **Hypothesis:** quality within noise of 008 (padding is masked and carries no labels), at about
  two thirds of the training time. Possible small differences come from the larger, variable
  batch (~24 users per optimizer step instead of 16, so ~10.5k instead of ~15.8k updates at the
  same learning rate) and from length-homogeneous micro-batches.
- **Config:** `configs/fashion_5core_rndcutoff_1ep_tok4096.yaml` = 008 plus
  `train.batch_tokens: 4096`. Same data version `v3-rndcutoff`, same eval set.
- **MLflow run:** `fashion-smollm2-135m_v3_rndcutoff_1ep_tok4096`

## Commands

```
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep_tok4096.yaml
#   interrupted? continue from the last resume point:
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep_tok4096.yaml train.resume=true
da-evaluate configs/fashion_5core_rndcutoff_1ep_tok4096.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff_1ep_tok4096/final
da-gate configs/fashion_5core_rndcutoff_1ep_tok4096.yaml   # candidate vs the current champion (007 or 008)
da-archive configs/fashion_5core_rndcutoff_1ep_tok4096.yaml
```

## Notes

- Compare loss curves with 008 by histories seen, not by step (MLflow x-axis = step, so
  rescale: 009 step x 24 vs 008 step x 16), plus the eval table on the same eval set.
- If quality matches, token batching becomes the default and makes the next experiment
  (`max_length` at the p99 history length, see the notebook's "Choosing `max_length`" table)
  affordable.

## Training speed (benchmark before the run)

![Epoch time and GPU memory per batching setting](figures/training-speed-2026-12-09.png)

| Run | Batching | Histories per step | Steps per epoch | Padding efficiency | s/step | Epoch | GPU memory |
|---|---|---|---|---|---|---|---|
| b (008) | 4 random histories x 4 accumulation | 16 | 15,787 | ~60% (est.) | 4.44 | 19.5 h | 23.1 GB |
| **tok (009)** | **4,096 tokens x 4, similar lengths** | **~24 (6.0 per micro-batch)** | **10,513** | **99.2%** | **4.53** | **13.2 h (-32%)** | **22.8 GB** |

Same step time and memory (a 4,096-token micro-batch never pads past 4 x 1,024), but each step
carries ~50% more real histories because almost no compute goes to padding: 1.48x the
throughput. 8,192 tokens was not tried: 8 histories x 1,024 (run c) already reached 44 GB and
swapped. Figure source: `figures/plot_training_speed.py`.

## Result

To run.
