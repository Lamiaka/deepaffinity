# 007: Random-cutoff split (same length as 006)

- **Date:** prepared 2026-12-09, run overnight 2026-12-09/10 (about 6 h of training)
- **Question:** evaluated on users it never trained on, at cutoffs placed at their own purchase
  times, how does DeepAffinity compare with the heuristics, with nothing else changed vs 006?
- **Hypothesis:** with per-user cutoffs the 24h horizon works as intended, so `h0_w7d` and
  `h24h_w7d` now differ. The gap to MCV stays about the same as in 006 (the model is still
  under-trained at 0.32 epoch); 008 tests training length on top of this.
- **Config:** `configs/fashion_5core_rndcutoff.yaml` = 006 plus `data.split.mode: random_cutoff`
  (10% of users held out by hashed user id, one seeded random cutoff each; training on the
  other 90% with full histories). Same 5,000 steps of 16 histories. New data version
  `v3-rndcutoff` with normalizer v3 and 10,000 eval users. Own registered model
  `deepaffinity-fashion_5core-rndcutoff`. Speed only: `model.gradient_checkpointing: false`
  (same maths, see Training speed below).
- **MLflow run:** `fashion-smollm2-135m_v3_rndcutoff`

## Commands

```
make preprocess CONFIG=configs/fashion_5core_rndcutoff.yaml   # done 2026-12-09; shared with 008, 009
caffeinate -i da-train configs/fashion_5core_rndcutoff.yaml
#   interrupted (sleep, crash, Ctrl+C)? continue from the last resume point (at most ~1 h lost):
caffeinate -i da-train configs/fashion_5core_rndcutoff.yaml train.resume=true
da-evaluate configs/fashion_5core_rndcutoff.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff/final
da-gate configs/fashion_5core_rndcutoff.yaml       # first version: promoted (no champion yet)
da-archive configs/fashion_5core_rndcutoff.yaml
```

## Notes

- **Not directly comparable with 004 and 006**: different evaluation users and cutoffs, and 006
  trained on the users this split holds out (it saw their pre-2018 history), so gating 006 on
  this eval set would flatter it. Compare the gap to the heuristics on each eval set instead;
  that is why 007 registers under its own name. Normalizer v3 vs v2 only differs for brands
  starting with "by".
- Data (`notebooks/data_check.ipynb`, 2026-12-09): 300,000 users, 2.37M purchases; 252,585
  training histories with 3.67M labels (18.7% `<unk>`), 10,000 eval users, no train/eval
  overlap. At 1,024 tokens (~90 tokens per event, ~11 events) 18.1% of histories are truncated
  and 13.2% of events dropped (oldest first, whole events); mean 627 tokens per history.
  5,000 steps x 16 = 0.32 epoch, as in 006.
- Collapse check: `predictions.parquet` gives distinct answers per aspect (004/006: color 4).

## Training speed (benchmark before the run)

30-step benchmarks on the M4 Pro, 2026-12-09, same data and config except the setting shown
(16 histories per optimizer step in all three). Epoch time = steps per epoch x s/step.

| Run | Setting | s/step | Epoch (15,787 steps) | GPU memory | vs a |
|---|---|---|---|---|---|
| a | gradient checkpointing, 4 histories x 4 accumulation (006's setting) | 6.04 | 26.5 h | 7.5 GB | |
| **b** | **no checkpointing, 4 x 4** (adopted) | **4.44** | **19.5 h** | **23.1 GB** | **-26%** |
| c | no checkpointing, 8 x 2 | 7.61 | 33.4 h | 44.3 GB | +26% (memory swap) |

Adopted b in `configs/fashion_5core_rndcutoff.yaml` (`model.gradient_checkpointing: false`).
Gradient checkpointing ON stores only each layer's input during the forward pass and recomputes
everything inside the layer (Q/K/V, attention, the 1,536-wide MLP activations, ...) during the
backward pass: little memory, one extra forward pass of compute. OFF (PyTorch's default) stores
every intermediate of every layer: ~3x the memory here, no recomputation. Same gradients either way. 007 (5,000 steps) ~6.2 h instead of ~8.4 h.
c is slower despite fewer, larger micro-batches: at 44 GB the Mac starts swapping.
Token batching (009) is compared in the [figure](figures/training-speed-2026-12-09.png).

## Result

To run.
