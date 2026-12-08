# Results

One folder per evaluated run, committed so results are reviewable without the data or
checkpoints (both are gitignored). Each holds:

- `results.json`: `da-evaluate` output (micro-F1, precision, recall per policy, model, aspect)
- `manifests/`: the preprocessing manifests the run used (config hashes, counts, coverage)
- `bundle.json`: the model bundle's metadata (text format, tokenizer fingerprint)
- `params.csv`, `train_metrics.csv`: the MLflow run's parameters and loss / lr curve
- `model_lineage.json`, `eval_lineage.json`, `config.yaml`, `gate_report.json`, `summary.json`:
  git commit, data hashes, resolved config, registry version and gate decision (newer runs)

Create a folder with `da-archive configs/<experiment>.yaml` after `da-evaluate` (and `da-gate`).
