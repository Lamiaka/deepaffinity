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

## Results so far

Current champion: run 012 (lab book [012](labbook/012-feature-category.md), Amazon 2018
Clothing 5-core with general category paths, random-cutoff split of held-out users, frozen
eval set of 20,000 users, paper setting `h24h_w7d`, micro-F1). **DeepAffinity beats the best
baseline** (MCV): mean 0.264 vs 0.228, carried by size (0.294 vs 0.200) and by values the user
bought before; on new values MCV is slightly ahead. Tables,
findings and the policy grid: **[results/README.md](results/README.md)**.

## Where things are

| Path | What | In git | Details |
|---|---|---|---|
| [`configs/`](configs/) | `base.yaml` + one config per experiment (inheritance, CLI overrides) | yes | [src README](src/deepaffinity/README.md#pipeline) |
| [`data/`](data/): `raw/`, `processed/<name>/<version>/` | downloads; preprocessed events, shards, eval sets + manifests | no | [data/README.md](data/README.md) |
| [`src/deepaffinity/`](src/deepaffinity/) | the package: features, preprocess, model, training, evaluation, serving, MLOps | yes | [src/deepaffinity/README.md](src/deepaffinity/README.md) |
| `models/SmolLM2-135M/` | pretrained backbone (downloaded automatically) | no | |
| `checkpoints/<run>/final/` | trained model bundles | no | |
| `mlflow.db` + `mlruns/` | MLflow runs, model registry (`champion` / `challenger`), registered models | no | [Tracking](src/deepaffinity/README.md#tracking-local) |
| `outputs/` | scratch: `da-evaluate` / `da-gate` / `da-embed` output, overwritten on rerun | no | |
| [`results/`](results/)`<date>_<run>/` | committed evidence per evaluated run (`da-archive`) | yes | [results/README.md](results/README.md) |
| [`labbook/`](labbook/) | one page per experiment: question, setup, result, next step | yes | [labbook/README.md](labbook/README.md) |
| [`app/`](app/) | Streamlit dashboard and your prediction UI | yes | [app/README.md](app/README.md) |
| [`notebooks/`](notebooks/) | `data_check.ipynb`: inspect a preprocessed data version before training (`uv sync --extra notebook`) | yes | |
| [`cloud/`](cloud/) | train on a cloud GPU (GCP Vertex AI): `da-cloud build / push-data / train / sweep / pull` | yes | [cloud/README.md](cloud/README.md) |
| [`tests/`](tests/) | unit, leakage, train/serve consistency, end-to-end | yes | |

## Quick start

```bash
uv sync --extra dev --extra hub --extra dashboard   # or: pip install -e ".[dev,hub,dashboard]"
make test     # unit tests + end-to-end pipeline on synthetic data (CPU, ~20 s)
make smoke    # same pipeline through the CLI
make mlflow   # MLflow UI;   streamlit run app/dashboard.py for the dashboard
```

Real data: download and preprocess as in [data/README.md](data/README.md).

## Run an experiment

One config, one lab book page, one results folder:

```bash
da-new <name> --from configs/<parent>.yaml [--data-version <v>]   # config + lab book page
make preprocess CONFIG=configs/<name>.yaml      # only for a new data version
da-train    configs/<name>.yaml                 # trains, logs and registers the model
da-evaluate configs/<name>.yaml checkpoint=checkpoints/<run>/final
da-gate     configs/<name>.yaml                 # champion or challenger
da-archive  configs/<name>.yaml                 # -> results/<date>_<run>/, then commit
```

Two rules keep results comparable:

- **Never rebuild a data version with different settings.** If you change anything about the
  data (filters, normaliser, split, target policy), give it a new `data.version`.
  Preprocessing refuses to overwrite an existing version that was built differently.
- **Commit before a long run.** Every run records the git commit it ran on, so uncommitted
  code means the result can't be traced back to the exact code.

Full recipe: [labbook/README.md](labbook/README.md#running-a-new-experiment). Serving and publishing:
[src/deepaffinity/README.md](src/deepaffinity/README.md#mlops-lineage-registry-promotion-gate-serving).

## Deviations from the paper

* Public Amazon reviews stand in for eBay purchases; review time stands in for purchase time.
* No search-query events (the public data has none). The code supports them (`event_type=query`).
* Smaller scale: 10K steps at effective batch 64 and context 1024, instead of 200K steps at 2048.
* Lower label frequency threshold (50 instead of 2,000) because the dataset is smaller.
* Amazon 2018 review times are day-granular, so the 24h gap means "a later day".
* Extension: evaluation over a grid of horizons (the paper fixes 24h).

## Citation

Please cite the original paper if you use this work.
