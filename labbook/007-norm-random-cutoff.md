# 007: Normalised values + random-cutoff split

- **Date:** planned (after 006)
- **Question:** how does DeepAffinity compare with the heuristics when evaluated on users it
  never trained on, at cutoffs placed at their own purchase times?
- **Hypothesis:** the 24h horizon now works as intended (measured from the user's last event,
  see "Target policies" in `data/README.md`), so `h0_w7d` and `h24h_w7d` differ, and the gap between
  same-session and long-term prediction becomes visible.
- **Config:** `configs/fashion_5core_norm_rndcutoff.yaml` = 006 (`normalizer: v2`, same model
  and training settings) + `data.split.mode: random_cutoff` (10% of users held out by hashed
  user id, one seeded random cutoff each; training on the other 90% with full histories).
  Own data folder `v1-norm-rndcutoff`.
- **MLflow run:** `fashion-smollm2-135m_norm_rndcutoff`

## Commands

```
make preprocess CONFIG=configs/fashion_5core_norm_rndcutoff.yaml
da-train configs/fashion_5core_norm_rndcutoff.yaml
da-evaluate configs/fashion_5core_norm_rndcutoff.yaml checkpoint=checkpoints/fashion-smollm2-135m_norm_rndcutoff/final
```

## Notes

- Not directly comparable with 004 and 006: different evaluation users and cutoffs. Compare
  each model against the heuristics on its own eval set.
- Training users see their full history (no global date), so the model also learns from
  2018 purchases; evaluation users are never seen.

## Result

To run.
