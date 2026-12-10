# 010: Three epochs (cloud L4)

- **Date:** prepared 2026-12-10, submitted to Vertex AI (one L4, europe-west4)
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

To run.
