# DeepAffinity: an open replication

Open-source replication of **DeepAffinity: Long-Term Aspect Preference Prediction in eCommerce
using Small Language Models** ([arXiv 2609.02468](https://arxiv.org/abs/2609.02468), RecTemp
workshop at RecSys 2026). The authors released no code and trained on private eBay data; this
repo rebuilds the method and its baselines on public Amazon review data, sized to train on a
MacBook (Apple MPS) or a single GPU.

**Task.** Given a user's time-ordered purchase history, predict the aspect values (brand, size,
colour, ...) of their next purchase in a given category, at least 24 hours ahead.

**Model.** Every event is written as structured text (`[ITEM_START][TITLE_START]...`) and closed
with a `[CLS]` token. The whole history goes through a causal SLM (SmolLM2-135M) once; the hidden
state at each `[CLS]` is an *Affinity Embedding*. It is concatenated with a category embedding
and fed to one linear head per aspect, trained with cross-entropy at every `[CLS]` at once.

## Status

| Component | Paper | Here |
|---|---|---|
| DeepAffinity (SmolLM2-135M + heads) | yes | `src/deepaffinity/modeling/model.py` |
| MCV / PMCV / MRV heuristics | yes | `src/deepaffinity/evaluation/heuristics.py` |
| Generative SFT baseline (QLoRA JSON) | yes | planned: LoRA (PEFT) / MLX on Apple silicon |
| Prompted LLMs (zero/few-shot, CoT) | yes | planned: MLX / Ollama |
| Extrinsic ranking (Recall@k) | yes | planned: LightGBM LambdaRank |

## Target policies

A target policy answers one question: **for a given history, which later purchase is the
"right answer" the model must predict?** It is a definition of the task, not part of the
model, so it lives in preprocessing only (`preprocess/targets.py`, `TargetPolicy`). Training
uses one policy; evaluation scores every model on a grid of them. Inference never picks targets.

A policy has four settings:

| Setting | Meaning |
|---|---|
| `horizon_hours` | Gap before a purchase can count. 24h (the paper) skips same-session buys, which reflect immediate intent rather than long-term preference |
| `window_days` | How long after the horizon a purchase can still count. `null` = no limit |
| `selection` | `first`: only the first qualifying purchase with that aspect. `all`: every qualifying purchase (evaluation only) |
| `min_history` | Minimum number of history events before a target is made |

A target is made per aspect: the purchase must carry that aspect (a purchase with a size but
no brand is a size target only). The target's category is the purchased item's category,
which is what the model is told at prediction time.

**Training** (`h24h`: 24h horizon, no window, first). After *every* history event at time t,
the label is the first purchase at or after t + 24h and before the training limit:

```
history ... e_k (t) ----24h----| first purchase with the aspect here = label for e_k's [CLS]
```

**Evaluation.** Each eval user has one cutoff. The history is everything before it, and the
targets are purchases in `[max(cutoff, t_last + horizon), cutoff + horizon + window)`, where
t_last is the last history event.

| Policy | Horizon | Window | Selection | What it measures |
|---|---|---|---|---|
| `h24h_w7d` | 24h | 7 days | first | The paper's setting |
| `h0_w7d` | 0 | 7 days | first | Includes same-session purchases |
| `h7d_w7d` | 7 days | 7 days | first | Preference one to two weeks out |
| `h30d_w30d` | 30 days | 30 days | first | Longer-term preference (one to two months out) |
| `h24h_w7d_all` | 24h | 7 days | all | Every purchase in the week, not just the first |
| `h24h_any` | 24h | none | first | The next purchase whenever it happens (most users covered) |

Read the grid as "how does accuracy change as we look further ahead, or ask for more?". Window
policies cover fewer users (16 to 27% of eval users on the 5-core data) than `h24h_any` (99%).

**Caveat with the temporal split.** With one global cutoff date, most users' last history
event is well before it, so the target window starts at the cutoff and the horizon mainly
moves the window's end. That is why `h0_w7d` and `h24h_w7d` give almost the same eval sets
here. With `random_cutoff`, cutoffs sit at a user's own purchase times and the horizon matters
as intended.

## Results

First run, 2026-12-08: Amazon 2018 Clothing, Shoes and Jewelry 5-core, temporal split at
2018-07-01, checkpoint `checkpoints/fashion5-smollm2-135m/final`. Micro-F1, gold `<unk>`
excluded. `DeepAffinity` always commits to a known value (like the baselines);
`DeepAffinity-abstain` may predict `<unk>`. The paper's numbers are on eBay data, so they are a
reference point, not a target.

**Paper setting (`h24h_w7d`) and the larger `h24h_any` set, per aspect**

| Model | Brand | Size | Color | Mean | Mean (`h24h_any`) |
|---|---|---|---|---|---|
| MCV | **0.388** | 0.182 | **0.266** | **0.279** | **0.287** |
| PMCV | 0.033 | 0.129 | 0.093 | 0.085 | 0.102 |
| MRV | 0.022 | 0.094 | 0.121 | 0.079 | 0.097 |
| DeepAffinity | 0.136 | **0.200** | 0.218 | 0.185 | 0.189 |
| DeepAffinity-abstain | 0.083 | 0.212 | 0.063 | 0.119 | 0.105 |
| *Paper DeepAffinity (eBay)* | *0.30* | *0.38* | *0.33* | *0.34* | |

`h24h_any` per aspect: MCV 0.381 / 0.177 / 0.303, MRV 0.042 / 0.164 / 0.085,
DeepAffinity 0.124 / 0.202 / 0.240.

**Mean F1 across the target-policy grid** (same 1,000 eval users)

| Policy | Examples per aspect | MCV | PMCV | MRV | DeepAffinity | DeepAffinity-abstain |
|---|---|---|---|---|---|---|
| `h0_w7d` | ~95 | 0.271 | 0.088 | 0.080 | 0.191 | 0.129 |
| `h24h_w7d` (paper) | ~100 | 0.279 | 0.085 | 0.079 | 0.185 | 0.119 |
| `h7d_w7d` | ~165 | 0.312 | 0.095 | 0.088 | 0.181 | 0.099 |
| `h30d_w30d` | ~500 | 0.287 | 0.097 | 0.092 | 0.189 | 0.103 |
| `h24h_w7d_all` | ~135 | 0.280 | 0.096 | 0.079 | 0.177 | 0.112 |
| `h24h_any` | ~600 | 0.287 | 0.102 | 0.097 | 0.189 | 0.105 |

**Training:** 5,000 steps x 16 histories (1,024 tokens, gradient checkpointing, bf16 on an
Apple M4 Pro), 8.5 h, about 6 s/step. Loss went from 5.5 to 4.3, mostly in the first 3,000 steps.

### Findings

- **Size is personal, and DeepAffinity wins it** (0.20 vs at best 0.18 for the baselines), which
  is the paper's core claim.
- **On Amazon, brand and color follow the category, not the user.** Users rarely re-buy a brand
  (PMCV and MRV brand F1 is about 0.04), while popular items dominate fine-grained categories, so
  the popularity baseline MCV is very strong (brand 0.38). This differs from eBay and caps what
  personalisation can add here.
- **DeepAffinity is under-trained on the category signal.** The run covered only about 0.29 of an
  epoch (80k of 279k training users), so most of the 10,000 category embeddings were barely
  updated. MCV memorises category to value counts exactly.
- **`<unk>` abstention costs a lot of recall.** `<unk>` is the most frequent training label (19%),
  so the abstaining variant often predicts it. Committing to the best known value lifts mean F1
  from 0.12 to 0.18-0.19.
- **The paper's eval set is small here.** About 100 examples per aspect under `h24h_w7d` means
  roughly ±0.09 (95%) on each F1, so only large gaps are meaningful. `h24h_any` and `h30d_w30d`
  are steadier.

### Next steps

1. Raise `preprocess.eval_max_users` to 10,000 for a trustworthy table.
2. Add a validation loss (held-out training users) to tell under-fitting from over-fitting.
3. Train about one full epoch with `model.max_length=512` (overnight on the M4 Pro).
4. Try a larger `model.category_dim` (for example 256).
5. Then the SFT and prompted-LLM baselines and the ranking evaluation.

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
  uses a grid, giving accuracy against prediction horizon.
* **Train/eval split** (`preprocess/split.py`, `data.split.mode`): `temporal` (paper: one
  global date `data.split_ts`) or `random_cutoff` (a seeded share of users is held out and
  never trained on; each held-out user gets their own random cutoff; optional
  `max_cutoff_ts` caps training at a date and puts all cutoffs after it).
* **Unknown values**: every aspect vocabulary starts with `<unk>`. Rare or unseen values are
  trained as `<unk>`; at evaluation, predicting `<unk>` is an abstention, the main F1 uses
  in-vocabulary targets (paper-comparable) and `gold_unk_rate` / `f1_incl_unk` report the rest.
* **Manifests**: each stage writes `manifest.json` (config hash, git SHA, counts, coverage).
  Training refuses shards built with a different tokenizer, text format or aspect order, and
  the model bundle stores all three so inference cannot drift.

Outputs live in `data/processed/<name>/<version>/{common,train,eval/<policy>}`.
The pretrained backbone is downloaded once into `models/SmolLM2-135M/` (automatic if missing), trained model bundles to
`checkpoints/<run_name>/` (both gitignored).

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

## Running a new experiment

Every experiment is one config, one lab book page and one results folder. Two rules keep it
sustainable:

* **A data version never changes meaning.** `data/processed/<name>/<version>/` is built once.
  If a change touches `data.*` or how training targets / labels / text are built, give it a
  new `data.version`; preprocessing refuses to overwrite a version built with other settings
  (`force=true` overrides, on purpose only). Model-only changes (steps, lr, batch) reuse the
  parent's data.
* **Every number is traceable.** Train, evaluate and gate record the git commit, so commit
  before a long run (a dirty tree is flagged in the lineage).

```bash
# 1. scaffold: config inheriting from the parent + lab book page + index row
da-new fashion-len512 --from configs/fashion_5core_norm.yaml \
       --data-version v2-len512 --question "does a shorter context hurt?"   # omit
                                                       # --data-version for model-only changes
# 2. edit configs/fashion-len512.yaml (e.g. model.max_length: 512), fill in the hypothesis
git add -A && git commit -m "experiment: fashion-len512"
# 3. run (preprocess only for a new data version)
make preprocess CONFIG=configs/fashion-len512.yaml
da-train configs/fashion-len512.yaml               # registers a new registry version
da-evaluate configs/fashion-len512.yaml checkpoint=checkpoints/fashion-len512/final
da-gate configs/fashion-len512.yaml                # champion or challenger
# 4. record
da-archive configs/fashion-len512.yaml             # -> results/<date>_fashion-len512/
#    write Result / Learnings in the lab book page, update its index row, commit
# 5. optional: publish the champion
da-publish configs/fashion-len512.yaml hub.repo_id=<hf-user>/deepaffinity-fashion
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # or: uv sync --all-extras
pip install -e ".[dev,hub]"   # uv: uv sync --extra dev --extra hub
make test           # unit tests + end-to-end pipeline on synthetic data (CPU, ~10 s)
make smoke          # same pipeline through the CLI
```

### Real data (Fashion replica)

1. Download the Amazon Reviews 2018 *Clothing, Shoes and Jewelry* review and metadata files
   (https://nijianmo.github.io/amazon/) into `data/raw/`.
2. `make preprocess CONFIG=configs/fashion.yaml`; read `common/manifest.json` for aspect
   coverage first.
3. `da-train configs/fashion.yaml` (MPS is picked automatically on a Mac; overnight run).
4. `da-evaluate configs/fashion.yaml checkpoint=checkpoints/fashion-smollm2-135m/final`
5. `da-gate configs/fashion.yaml` to decide whether the new model replaces the champion.
6. `make mlflow` to compare runs; `da-publish configs/fashion.yaml
   hub.repo_id=<user>/<repo>` to publish a model to the Hugging Face Hub.

Any config value can be overridden on the command line, e.g.
`da-train configs/fashion.yaml model.structured=false run_name=plain-text` (after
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

## Deviations from the paper

* Public Amazon reviews stand in for eBay purchases; review time stands in for purchase time.
* No search-query events (the public data has none). The code supports them (`event_type=query`).
* Smaller scale: 10K steps at effective batch 64 and context 1024, instead of 200K steps at 2048.
* Lower label frequency threshold (50 instead of 2,000) because the dataset is smaller.
* Amazon 2018 review times are day-granular, so the 24h gap means "a later day".
* Extension: evaluation over a grid of horizons (the paper fixes 24h).

## Citation

Please cite the original paper if you use this work.
