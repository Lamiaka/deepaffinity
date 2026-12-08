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
             ▼                           ▼                             ▼
   da-preprocess-train         da-preprocess-eval             da-preprocess-infer
   cut at split, ONE target    cut at split, a GRID of        cut at a cutoff,
   policy, build vocab,        target policies, frozen        no targets
   tokenize to shards          train vocab
             │                           │                             │
             ▼                           ▼                             ▼
         da-train ──► model bundle ──► da-evaluate               da-embed
                          │            (baselines + model,       (Affinity Embeddings)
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

Outputs live in `data/processed/<name>/<version>/{common,train,eval/<policy>,infer}`.
The pretrained backbone is downloaded once into `models/SmolLM2-135M/` (automatic if missing), trained model bundles to
`checkpoints/<run_name>/` (both gitignored).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # or: uv sync --all-extras
pip install -e ".[dev,track,hub]"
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
5. `make mlflow` to compare runs; `python -m deepaffinity.hub <bundle> <user>/<repo>` to
   publish a model to the Hugging Face Hub.

Any config value can be overridden on the command line, e.g.
`da-train configs/fashion.yaml model.structured=false run_name=plain-text` (after
re-running `da-preprocess-train` with the same override; training checks they match).

## Layout

```
configs/      base.yaml + one file per dataset (base: inheritance, CLI overrides)
src/deepaffinity/
  features/     shared by training and inference: schema, cleaning, text, encoding, vocab
  preprocess/   common.py, train.py, eval.py, infer.py, targets.py, sources/
  modeling/     model.py (backbone + category embedding + heads), bundle.py
  training/     shard dataset, training loop
  evaluation/   metrics, heuristic baselines, evaluate.py
  inference/    Predictor (online), embed.py (batch)
  tracking.py   MLflow (or none) behind one interface
  hub.py        publish a bundle to the Hugging Face Hub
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
