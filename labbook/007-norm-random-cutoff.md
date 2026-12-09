# 007: Random-cutoff split (same length as 006)

- **Date:** prepared 2026-12-09, trained and evaluated 2026-12-09 (6.3 h of training on the M4 Pro, 4.5 s/step)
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
every intermediate of every layer: ~3x the memory here, no recomputation. Same gradients either way. 007 (5,000 steps) ~6.2 h instead of ~8.4 h; actual 6.3 h (4.5 s/step), as predicted.
c is slower despite fewer, larger micro-batches: at 44 GB the Mac starts swapping.
Token batching (009) is compared in the [figure](figures/training-speed-2026-12-09.png).

## Result

Evaluated 2026-12-09 on the 10,000 held-out users (`v3-rndcutoff` eval set), checkpoint
`checkpoints/fashion-smollm2-135m_v3_rndcutoff/final`. Micro-F1, gold `<unk>` excluded.

**`h24h_w7d` (paper setting), per aspect** (~6,400 examples per aspect: 5,688 brand,
7,268 size, 6,122 color)

| Model | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | **0.504** | **0.222** | **0.371** | **0.366** |
| PMCV | 0.136 | 0.196 | 0.131 | 0.154 |
| MRV | 0.138 | 0.195 | 0.127 | 0.153 |
| DeepAffinity | 0.142 | 0.205 | 0.275 | 0.207 |
| DeepAffinity-abstain | 0.091 | 0.208 | 0.105 | 0.135 |

**Mean F1 across the target-policy grid**

| Policy | Examples per aspect | MCV | PMCV | MRV | DeepAffinity | DeepAffinity-abstain |
|---|---|---|---|---|---|---|
| `h0_w7d` | ~6,350 | 0.366 | 0.154 | 0.153 | 0.207 | 0.135 |
| `h24h_w7d` (paper) | ~6,360 | 0.366 | 0.154 | 0.153 | 0.207 | 0.135 |
| `h7d_w7d` | ~6,100 | 0.365 | 0.153 | 0.152 | 0.207 | 0.136 |
| `h30d_w30d` | ~5,570 | 0.363 | 0.152 | 0.151 | 0.205 | 0.133 |
| `h24h_w7d_all` | ~10,200 | 0.370 | 0.153 | 0.152 | 0.199 | 0.130 |
| `h24h_any` | ~7,360 | 0.364 | 0.157 | 0.156 | 0.207 | 0.134 |

**Findings**

1. **The eval set is now big enough to trust.** ~6,000 examples per aspect instead of ~100
   (004/006), so the standard error of an F1 near 0.2 is about 0.005 instead of about 0.04.
   Differences of 0.01-0.02 between models are now real; on 004/006's sets they were noise.
2. **DeepAffinity beats the personal heuristics PMCV and MRV** (0.207 vs 0.154 mean), mostly
   on color (0.275 vs 0.13), **but is far behind MCV** (0.366). The gap is almost all brand:
   MCV 0.504 vs 0.142. Half of the time the next purchase's brand is the brand the user bought
   most often, and the model, which predicts brand as a classification over the whole brand
   vocabulary, has not learned to copy it from the history after 0.32 epoch. Size is close
   (0.205 vs 0.222).
3. **The hypothesis that `h0_w7d` and `h24h_w7d` now differ is refuted**: the two sets are
   almost identical (6,354 vs 6,359 examples, same scores). Likely cause: Amazon 2018 review
   timestamps have day resolution, so the first purchase after a cutoff placed at a purchase
   is at least a day later anyway, and a 24 h gap removes almost nothing. On this data the
   horizon only starts to matter at 7 days. To confirm: share of `events.ts` divisible by 86,400.
4. Committing still beats abstaining (0.207 vs 0.135): the `<unk>` rule from 005 holds.
5. Not comparable with 006's 0.182 (different users, cutoffs, normalizer); compare the gap to
   MCV on each set: 006 0.182 vs 0.265 (69% of MCV), 007 0.207 vs 0.366 (57%). MCV is much
   stronger on this set (brand 0.50 vs 0.38); not yet checked why (candidates: per-user cutoffs
   leave longer histories before the target, different users, normalizer v3).

### 006 vs 007 on a shared eval set

Neither model's own eval set is fair to the other (006 trained on 007's held-out users before
2018-07-01; 007 trained on the post-2018-07-01 purchases 006 is scored on), so
`configs/compare_006_007.yaml` builds data version `v3-rndcutoff-after2018`: 007's held-out
users, random cutoffs on or after 2018-07-01. Neither model saw any target. 1,942 users,
~1,140 examples per aspect at `h24h_w7d` (1,053 brand, 1,344 size, 1,031 color).

```
da-evaluate configs/compare_006_007.yaml checkpoint=checkpoints/fashion-smollm2-135m_norm/final eval.output_dir=outputs/eval/compare/006
da-evaluate configs/compare_006_007.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff/final eval.output_dir=outputs/eval/compare/007
```

| `h24h_w7d` | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | **0.352** | 0.213 | **0.252** | **0.272** |
| PMCV | 0.042 | 0.208 | 0.096 | 0.116 |
| MRV | 0.039 | 0.211 | 0.098 | 0.116 |
| DeepAffinity 006 (temporal split) | 0.120 | **0.233** | 0.219 | 0.191 |
| DeepAffinity 007 (random cutoff) | 0.138 | 0.219 | 0.221 | 0.193 |

Mean F1 across all six policies: 006 0.190-0.194, 007 0.192-0.194.

- **The split does not change model quality**: 0.191 vs 0.193, well inside the noise at
  ~1,100 examples per aspect (standard error about 0.012 per aspect). 007 is slightly better on
  brand (+0.018), 006 on size (+0.014), color is equal. The random-cutoff split is worth keeping
  for its larger, cleaner eval set, not for a better model.
- 006 had trained on these users' pre-2018 histories and gains nothing from it.
- **MCV's brand score depends on where the cutoff falls**: 0.352 here (cutoffs after
  2018-07-01) vs 0.504 on 007's own set (cutoffs anywhere in a history). Random cutoffs earlier
  in a history seem to favour repeat-brand purchases; not investigated further.

**Next:** 008 (one full epoch) tests whether more training closes the brand gap. If it
does not, the model needs a way to point at values in the user's history (for example
history-value features, as the paper's ranker uses, or a copy mechanism), not just more steps.

