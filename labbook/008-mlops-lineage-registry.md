# 008: Lineage, model registry, promotion gate and serving

- **Date:** 2026-12-08
- **Question:** can every reported number be traced back to the exact code, config and data that
  produced it, and can a new model replace the current one only when it is measurably better?
- **Hypothesis:** n/a (infrastructure). Success = a model on the Hub, its registry version, its
  training run and its eval/gate runs all point at each other.
- **Config:** new `registry`, `gate` and `hub` sections in `configs/base.yaml`
- **Git SHA / MLflow run:** first runs to carry it: 006 (`fashion-smollm2-135m_norm`)

## What was added

- `lineage.py`: git commit + dirty flag, resolved config + hash, every preprocessing manifest,
  SHA-256 of each stage's output files, package versions, MLflow run id. Written to
  `lineage.json` / `config.yaml` in every bundle, logged to the run, copied to registry tags.
- `eval_set_id`: hash of eval users + each policy's examples; results are comparable only if
  they share it.
- `registry.py` + `da-train`: each run logs the bundle as a standard MLflow pyfunc model
  (`serving/pyfunc.py`, weights + code included) and registers it as `deepaffinity-<data.name>`
  version N. (First version uploaded only bundle metadata; changed the same day, see below.)
- `da-gate`: candidate vs `champion` on the same eval set; promote if mean F1 on `h24h_w7d`
  improves by >= 0.005, else alias `challenger`. Report in `outputs/gate/<run>/`.
- `da-publish`: Hub upload with a generated model card (results + lineage table); the Hub commit
  is written back to the registry version (`hf_repo`, `hf_revision`).
- Serving: `mlflow models serve -m models:/deepaffinity-<data>@champion` (`/invocations`,
  `output: "embedding"` for embeddings); `Dockerfile` = generic CPU image around it; CI builds and
  smoke-tests the image, a `v*` tag pushes it to ghcr.io. (First version was a custom FastAPI
  `da-serve`, removed the same day.)
- Tracking stays local (`mlflow.db`): DagsHub registration was closed on 2026-12-08. A hosted
  server can be added later via `MLFLOW_TRACKING_URI` without code changes.
- Workflow helpers: `da-new` (config + lab book page), `da-archive` (results/ snapshot), and a
  guard that stops preprocessing from overwriting a data version built with other settings.

## Commands after run 006 finishes

```
da-evaluate configs/fashion_5core_norm.yaml checkpoint=checkpoints/fashion-smollm2-135m_norm/final
# run 004's checkpoint predates lineage and the registry, so name it explicitly the first time:
da-gate configs/fashion_5core_norm.yaml champion=checkpoints/fashion5-smollm2-135m/final
da-publish configs/fashion_5core_norm.yaml hub.repo_id=<hf-user>/deepaffinity-fashion   # if promoted
```

## Learnings

- 2026-12-08 review: use MLflow as ML engineers do instead of re-implementing it. The tracker
  wrapper, the `tracking.backend` switch, the FastAPI server and the "weights live elsewhere"
  registry tags were replaced by plain `mlflow` calls, a pyfunc model and `mlflow models serve`.
  Cost: each registered version stores its own copy of the weights (~540 MB in `mlruns/`); gain:
  `models:/…@champion` loads and serves anywhere with no project-specific code.
- Re-scoring the champion on the candidate's eval set avoids comparing numbers from different
  eval sets (the 004 vs 006 problem: v1 vs v2 values).

## Next steps

- Run 006 with the new code so it is the first fully traced model, then gate and publish it.
- Optional: `make` targets for gate / publish / serve (Makefile is edited by hand).
