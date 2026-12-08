# 005: Abstain or commit? The `<unk>` decision rule

- **Date:** 2026-12-08
- **Question:** why does DeepAffinity have high precision but tiny recall?
- **Config:** evaluation only, checkpoint from 004

## Result

`<unk>` is the most frequent training label (19%), so plain argmax often picks it and the
model abstains. Precision 0.25 to 0.37, recall 0.02 to 0.18. Scoring the best known value
instead (argmax excluding `<unk>`, like the baselines, which always answer):

| Variant | `h24h_w7d` mean F1 | `h24h_any` mean F1 |
|---|---|---|
| DeepAffinity-abstain (argmax incl. `<unk>`) | 0.119 | 0.105 |
| DeepAffinity (best known value) | 0.185 | 0.189 |

`da-evaluate` now reports both rows; `Predictor.predict_many(..., allow_unk=False)` is the
default.

## Learnings

- Evaluate the decision rule, not only the scores. A useful abstention would need a calibrated
  threshold on p(`<unk>`), not argmax.

## Next steps

- Precision-recall curve over a p(`<unk>`) threshold.
