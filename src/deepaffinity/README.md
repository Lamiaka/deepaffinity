# Code

How the package fits together: the pipeline, the modules, and the MLOps around them (lineage,
registry, promotion gate, serving, MLflow tracking). Data and task definition:
[data/README.md](../../data/README.md). Results: [results/README.md](../../results/README.md).

## Pipeline

```
raw data ──► da-preprocess-common ──► common/events.parquet  (clean, filter users)
                                         │
             ┌───────────────────────────┼─────────────────────────────┐
             ▼                           ▼                             │
   da-preprocess-train         da-preprocess-eval                      │
   cut at split, ONE target    cut at split, a GRID of                 │
   policy, build vocab,        target policies, frozen                 │
   tokenize to shards          train vocab                             │
             │                           │                             ▼
             ▼                           ▼                         da-embed
         da-train ──► model bundle ──► da-evaluate             (Affinity Embeddings,
                          │            (baselines + model,      one per user)
                          ▼             F1 per policy)
                 inference.Predictor  (online, used by app/)
```

* **Shared feature code** (`features/`): event schema, cleaning, text format, encoding, label
  lookup. Training shards, evaluation and the online Predictor all go through it, and a test
  checks that the Predictor reproduces the training shards token for token.
* **Target policies** (`preprocess/targets.py`): gap after the history (24h in the paper),
  look-ahead window, first vs all purchases, minimum history. Training uses one; evaluation
  uses a grid. Details, the train/eval split and `<unk>` handling: [data/README.md](../../data/README.md#task-definition).
* **Manifests**: each stage writes `manifest.json` (config hash, git SHA, counts, coverage).
  Training refuses shards built with a different tokenizer, text format or aspect order, and
  the model bundle stores all three so inference cannot drift.

Outputs live in `data/processed/<name>/<version>/{common,train,eval/<policy>}`.
The pretrained backbone is downloaded once into `models/SmolLM2-135M/` (automatic if missing), trained model bundles to
`checkpoints/<run_name>/` (both gitignored).

Any config value can be overridden on the command line, e.g.
`da-train configs/fashion_5core_norm.yaml model.structured=false run_name=plain-text` (after
re-running `da-preprocess-train` with the same override; training checks they match).

## Layout

```
configs/      base.yaml + one file per dataset (base: inheritance, CLI overrides)
src/deepaffinity/
  features/     shared by training and inference: schema, cleaning, text, encoding, vocab
  preprocess/   common.py, train.py, eval.py, targets.py, split.py, sources/
  modeling/     model.py (backbone + category embedding + heads), bundle.py
  training/     shard dataset, training loop
  evaluation/   metrics, heuristic baselines, evaluate.py, gate.py (champion/challenger)
  inference/    Predictor (online), embed.py (batch)
  serving/      pyfunc.py: the model as an MLflow pyfunc model (served by mlflow models serve)
  lineage.py    git + config + data hashes for every run and bundle
  registry.py   MLflow Model Registry: register a run's model, aliases, version tags
  modelcard.py  Hub model card from lineage and results
  experiment.py da-new (config + lab book page), da-archive (results/ snapshot)
  tracking.py   MLflow setup (tracking URI + experiment); code calls mlflow directly
  hub.py        da-publish: bundle + model card to the Hugging Face Hub
tests/        unit, leakage, train/serve consistency and end-to-end tests
labbook/      one page per experiment: question, setup, result, next step
app/          UI for exploring model predictions
```

## MLOps: lineage, registry, promotion gate, serving

```
 git commit ─┐
 config ─────┼─> da-train ──> bundle (weights + lineage.json + config.yaml) ──> da-publish ──> HF Hub
 data hashes ┘      │                                                              │ revision
                    └─> MLflow run ──> registry version N ──> da-gate ──> alias champion / challenger
                         (MLflow pyfunc model)                           │
                                     mlflow models serve -m models:/deepaffinity-<data>@champion
```

**Lineage.** Every training run, evaluation and gate decision records the git commit (and
whether the tree had uncommitted changes), the fully resolved config and its hash, every
preprocessing manifest with a SHA-256 of each stage's output files, the package versions and the
MLflow run id (`src/deepaffinity/lineage.py`). It is stored in two places that point at each
other: `lineage.json` + `config.yaml` inside the model bundle, and the MLflow run (tags such as
`git_sha`, `config_hash`, `data.train.shards.parquet.sha256`, and the full record under
`lineage/`). A registry version links to that run and only adds what the run cannot know: the gate
decision and, once published, the Hub copy (`hf_repo`, `hf_revision`). Evaluations also record an `eval_set_id` (hash of
the eval users and every policy's examples): two numbers are comparable only if they share it,
and an eval run tags the training run of the checkpoint it scored.

**Registry and gate.** `da-train` logs `checkpoints/<run>/final` as a standard MLflow model
(`mlflow.pyfunc`, `src/deepaffinity/serving/pyfunc.py`: the full bundle, weights included, plus
this package's code) and registers it as a new version of `deepaffinity-<data.name>`. Each
version is therefore self-contained (~540 MB in `mlruns/` for the 135M backbone) and loads with
plain MLflow: `mlflow.pyfunc.load_model("models:/deepaffinity-fashion@champion")`. Then:

```bash
da-gate configs/fashion_5core_norm.yaml          # candidate = train.output_dir/final
da-gate configs/x.yaml candidate=<bundle> champion=<bundle>   # explicit, no registry needed
```

scores the candidate and the current `champion` on the same eval set and promotes it if
`gate.metric` on `gate.policy` improves by at least `gate.min_delta` (defaults: mean F1 on
`h24h_w7d`, +0.005). Otherwise it becomes `challenger`. The report goes to
`outputs/gate/<run>/gate_report.json`, a tracking run and the version's tags;
`gate.fail_on_reject=true` makes it exit 1 for CI.
The report also holds a 95% interval for the delta from a paired bootstrap over eval users
(`gate.bootstrap` resamples, 0 = off); it informs, the `min_delta` rule still decides.

**Error analysis.** `da-analyze` reads the `predictions.parquet` that `da-evaluate` writes and
breaks micro-F1 down by history length, repeat vs new value (was the gold value bought before?)
and category support (training purchases sharing the target's exact category path):

```bash
da-analyze configs/x.yaml                                   # predictions = eval.output_dir
da-analyze configs/x.yaml compare=outputs/eval/<other-run>  # + paired bootstrap 95% CI
```

Output: tables on screen and `outputs/analysis/<run>/analysis.json`.

**Publishing.** `da-publish configs/x.yaml hub.repo_id=<user>/<repo>` uploads the bundle with a
model card generated from its lineage, results and gate report, then tags the registry version
with `hf_repo` and `hf_revision`, so you can always tell which Hub commit a version became.

**Serving.** Plain MLflow model serving, no custom server. Request: a list of
`{"history": [event, ...], "category": "...", "aspects"?: [...], "top_k"?: 5, "allow_unk"?: false}`
(add `"output": "embedding"` for the Affinity Embedding); response: top-k values with
probabilities per aspect.

```bash
mlflow models serve -m models:/deepaffinity-fashion@champion --env-manager local -p 5000
curl localhost:5000/invocations -H 'content-type: application/json' \
  -d '{"inputs": [{"history": [{"ts": 1600000000, "text": "running shoe", "category": "Shoes",
       "aspects": {"size": "9"}}], "category": "Shoes"}]}'
mlflow models build-docker -m models:/deepaffinity-fashion@champion -n deepaffinity-champion
```

`da-export-model <bundle> <dir>` writes the same MLflow model to a folder (for a checkpoint that
was never registered). The `Dockerfile` is a generic CPU image running `mlflow models serve` on a
model mounted at `/model` (or `MODEL_URI`). The `Docker` workflow builds and smoke-tests it on a
toy model only when something the image depends on changes (or when started by hand); a `v*` tag
runs the same check and then pushes it to `ghcr.io/<owner>/<repo>` with a GitHub release. The
`CI` workflow (lint, tests, toy end-to-end run) skips commits that only touch docs, the lab book
or results.

### Tracking (local)

Runs, the model registry and aliases live in `mlflow.db` (+ run files in `mlruns/`) at the
repo root; `make mlflow` opens the UI and the Streamlit dashboard reads the same file. Both are
gitignored, so back them up with the rest of your Mac (Time Machine), or copy them before big
changes: `sqlite3 mlflow.db ".backup mlflow-$(date +%F).db"`. What is shared publicly is the
committed `results/` folders, the lab book and the model cards on the Hub. To move to a hosted
MLflow server later, export `MLFLOW_TRACKING_URI` (it beats `tracking.tracking_uri`); no code
changes.
