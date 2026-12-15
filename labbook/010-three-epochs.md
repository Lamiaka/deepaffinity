# 010: Three epochs (cloud L4)

- **Date:** prepared 2026-12-10; ran on Vertex AI (one Spot L4, europe-west4) 2026-12-11 11:31 to
  2026-12-12 13:18 CET; evaluated 2026-12-14
- **Question:** does training past one epoch keep improving DeepAffinity, in particular brand
  (still climbing at the end of 008's epoch: 0.180 at step 6,000 → 0.222 final), or does it
  start to overfit?
- **Hypothesis:** epoch 2 still helps brand and size; by epoch 3 the gain flattens or reverses
  on the eval set.
- **Config:** `configs/fashion_5core_rndcutoff_3ep_tok4096.yaml` = 009 plus `train.epochs: 3.0`
  and a bundle at the end of each epoch (`save_every: 10513`). Same data version `v3-rndcutoff`
  and eval set as 007-009. Compared with 009 (1 epoch, same batching).
- **MLflow run:** `fashion-smollm2-135m_v3_rndcutoff_3ep_tok4096` (imported by `da-cloud pull`)

## Commands

```
da-cloud build                                   # the image must contain this config
da-cloud train configs/fashion_5core_rndcutoff_3ep_tok4096.yaml --no-evaluate
da-cloud status        # / e-mail from cloud/gcp/alerts.sh
da-cloud pull fashion-smollm2-135m_v3_rndcutoff_3ep_tok4096
# one evaluation per epoch bundle + final:
for s in step-10513 step-21026; do
  da-evaluate configs/fashion_5core_rndcutoff_3ep_tok4096.yaml \
    checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff_3ep_tok4096/$s \
    eval.output_dir=outputs/eval/010-epochs/$s
done
da-evaluate configs/fashion_5core_rndcutoff_3ep_tok4096.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff_3ep_tok4096/final
da-gate configs/fashion_5core_rndcutoff_3ep_tok4096.yaml
da-archive configs/fashion_5core_rndcutoff_3ep_tok4096.yaml
```

## Notes

- No validation loss (Lamia, 2026-12-10: run now rather than wait for it). The per-epoch
  evaluations show over-fitting after the fact, but choosing the epoch by eval F1 tunes on the
  test set: report the final model as the result, the per-epoch numbers as a learning curve.
- The epoch-1 bundle of 010 is not identical to 009: the learning rate at step 10,513 is still
  high (cosine over 3 epochs), whereas 009 ends fully decayed.
- Hardware: L4 (24 GB) instead of the M4 Pro. 009's setting used ~23 GB on the Mac; if the job
  runs out of memory, rerun with `-- train.batch_tokens=3072` (a second change: note it here).
- Expected time: unknown until the first steps (guess 2-4x the Mac's 4.5 s/step).

## Result

Mean micro-F1 on `h24h_w7d` (v3-rndcutoff eval set, ~6,400 examples per aspect), one bundle per epoch:

| Model | Brand | Size | Color | Mean |
|---|---|---|---|---|
| 009 (1 epoch, fully decayed LR) | 0.211 | 0.259 | 0.283 | 0.251 |
| 010 epoch 1 (step 10,513) | 0.241 | 0.265 | 0.288 | 0.265 |
| 010 epoch 2 (step 21,026) | 0.271 | 0.296 | 0.290 | 0.286 |
| **010 epoch 3 (final)** | **0.272** | **0.297** | **0.292** | **0.287** |
| 010 final, abstain | 0.256 | 0.301 | 0.202 | 0.253 |
| MCV | 0.504 | 0.222 | 0.371 | 0.366 |

- **Gate:** promoted over 008 (+0.0273): champion v4 of `deepaffinity-fashion_5core-rndcutoff`.
  Archived in `results/2026-12-14_fashion-smollm2-135m_v3_rndcutoff_3ep_tok4096/`.
- Other policies agree (DA 0.276-0.287, MCV 0.363-0.370); `h0_w7d` again equals `h24h_w7d`.
- **Time:** 31,539 steps at ~0.74 s/step on the L4 (~6x the M4 Pro's 4.5 s/step), so about 6.5 h
  of training; 6.7 h processing time in total including steps replayed after ~4 Spot preemptions
  (each resume replays up to 500 steps: overlapping loss points around steps 9,000-11,500). Queueing
  between attempts is not counted; Vertex's "duration" (4 h 14) covers only the last attempt. No out-of-memory at `batch_tokens` 4,096.

### Findings

1. **Hypothesis half right.** Epoch 2 helps a lot (+0.021, brand +0.030, size +0.031); epoch 3
   barely (+0.0015). No sign of over-fitting on the eval set, but the curve is flat: more epochs
   of the same data are not the next lever.
2. **Brand gained most** (0.211 → 0.272) but is still far below MCV (0.504); size stays above MCV
   (0.297 vs 0.222). The remaining gap to MCV is almost entirely brand, then color.
3. **Abstention gap shrank** (mean 0.253 vs 0.287): the model predicts `<unk>` less often after
   more training, especially for brand.
4. **Open question:** 010's epoch-1 bundle (0.265) beats 009 (0.251) although 009 saw the same
   data and ended with a fully decayed LR. Possible causes: CUDA vs MPS numerics, different
   shuffling on another machine, or the higher LR at that point simply learning faster. Not
   tested; one way is to rerun 009 on the L4 (~2.2 h of GPU).
5. Epochs were chosen before the run; the per-epoch numbers are a learning curve, not a model
   selection (no validation set).

## Error analysis (2026-12-14)

`da-analyze configs/fashion_5core_rndcutoff_3ep_tok4096.yaml compare=outputs/eval/fashion-smollm2-135m_v3_rndcutoff_1ep`
on `h24h_w7d` (micro-F1, gold `<unk>` excluded):

| Slice (share of targets) | MCV brand | DA brand | MCV mean | DA mean |
|---|---|---|---|---|
| Category path with 100+ training purchases (~65%) | 0.255 | 0.284 | 0.253 | **0.294** |
| Category path with 10-99 (~18%) | 0.965 | 0.341 | 0.582 | 0.310 |
| Category path with <10 (~17%) | 0.930 | 0.146 | 0.565 | 0.233 |

1. **MCV's lead is mostly an artifact of the Amazon 2018 categories.** Many category paths end in
   the product's bullet points ("100% Cotton", "Imported", long feature sentences), so the
   deepest level identifies the item and MCV, which backs off from the deepest level it has
   seen, looks the item's brand up. Refitting MCV with each path cut at the first level shared by
   fewer than 100 training purchases (after reproducing the official MCV exactly: 0.505 / 0.369 /
   0.220) gives MCV mean **0.252** (brand 0.248, color 0.306, size 0.202) vs DeepAffinity 0.287.
   On a clean taxonomy, which is what the paper's eBay categories are, DeepAffinity beats MCV.
2. **Brand is rarely a repeat:** the gold brand was bought by the user before for 6% of targets
   (color 16%, size 24%). On those repeats PMCV gets 0.81 and DeepAffinity 0.49: the model does
   not copy well from the history.
3. **History length** helps size (0.27 with 1 event → 0.32 with 9+), not brand or color.
4. **Paired bootstrap over users (95% CI of the mean-F1 delta):** 010 − 008 +0.027 [0.023, 0.032];
   010 − 009 +0.036 [0.032, 0.041]; 009 − 008 −0.009 [−0.012, −0.006] (token batching's loss
   is real).
5. Next: clean the category paths as a new data version (retrain DeepAffinity, re-score every
   baseline) so the reference baseline is fair; a copy mechanism / history-value features for
   repeats after that.

