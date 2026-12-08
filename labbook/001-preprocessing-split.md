# 001: Split preprocessing into training, evaluation and inference pipelines

- **Date:** 2026-12-05
- **Question:** can training and inference share exactly one definition of the model input,
  with target selection only where it belongs?
- **Design:** shared `features/`; `preprocess/{common,train,eval,infer}.py`; target policies
  (one for training, a grid for evaluation); manifests; model bundle with text format and
  tokenizer fingerprint.

## Result

29 tests pass, including: Predictor reproduces training shards token for token; no
post-split events in shards; training refuses mismatched shards; tampered bundle rejected.
Smoke run on synthetic data produces F1 per model x policy.

## Next steps

- See the review notes in the project thread (eval user sampling, heuristics vocabulary,
  long-history context).
