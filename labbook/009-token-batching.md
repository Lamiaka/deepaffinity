# 009: Fixed-token batching

- **Date:** trained 2026-12-10 20:45 to 2026-12-11 09:50 on the M4 Pro (13.1 h), evaluated 2026-12-11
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

Same eval set as 007/008 (~6,400 examples per aspect at `h24h_w7d`). Training time **13.1 h vs
20.5 h** for 008 (-36%, as benchmarked: 10,513 steps at ~4.5 s). Final training loss 3.75.

**DeepAffinity, 008 (4 histories per micro-batch) → 009 (4,096 tokens per micro-batch)**

| Policy | Brand | Size | Color | Mean |
|---|---|---|---|---|
| `h24h_w7d` (paper) | 0.222 → 0.211 | 0.272 → 0.259 | 0.285 → 0.283 | 0.260 → **0.251** |
| `h24h_any` | 0.223 → 0.213 | 0.268 → 0.257 | 0.284 → 0.282 | 0.258 → 0.251 |
| `h30d_w30d` | 0.217 → 0.209 | 0.267 → 0.254 | 0.280 → 0.278 | 0.254 → 0.247 |
| DeepAffinity-abstain, `h24h_w7d` | 0.185 → 0.173 | 0.272 → 0.263 | 0.162 → 0.158 | 0.206 → 0.198 |

Baselines unchanged (MCV 0.366). All six policies: 009 0.241-0.251 vs 008 0.249-0.260.

**Findings**

1. **Hypothesis partly refuted: token batching is not free.** 009 is 0.009 mean F1 below 008,
   and the drop is consistent across every policy and aspect (brand -0.011, size -0.013, color
   -0.002). Individually these are within about 2 standard errors, but the same sign everywhere
   on the same examples makes a small real loss likely.
2. **Likely cause: fewer, larger updates at the same learning rate.** The epoch has 10,513
   optimizer steps of ~24 histories instead of 15,787 of 16. Same data, but 33% fewer updates;
   with the learning rate unchanged, the model moves less in total. 008's learning curve shows
   the model was still improving at the end of the epoch, so fewer updates cost something.
   Length-homogeneous micro-batches (short histories together) may add a little.
3. **Trade-off:** 36% less time for about 3.5% less mean F1 (0.251 vs 0.260). Worth it for
   exploration runs; for a final model, either scale the learning rate or train a bit longer.

**Next:** keep token batching for speed (010 uses it, and is compared with 009, so its epoch
effect is clean), and test the fix as its own experiment: 009 with the learning rate scaled
for the ~1.5x larger batch (square-root rule: 5e-4 x 1.22 ≈ 6e-4). If that recovers 008's
0.260, token batching becomes the default.
