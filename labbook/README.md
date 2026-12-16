# Lab book

One page per experiment, named `NNN-short-name.md`. `da-new <name> --from <config>` creates the
page (from `_template.md`), its config and the index row; see [Running a new experiment](#running-a-new-experiment) below.
Link each page to its MLflow run(s) and the git SHA. Record negative results too.

| # | Experiment | Status | Mean F1, `h24h_w7d` (eval set) | Page |
|---|---|---|---|---|
| 000 | Repo setup and smoke test | done | n/a | [000](000-setup.md) |
| 001 | Preprocessing split (train / eval / infer) | done | n/a | [001](001-preprocessing-split.md) |
| 002 | Amazon 2018 data and variant-copy collapse | done | n/a | [002](002-amazon-data-variant-collapse.md) |
| 003 | Switchable split and `<unk>` label | done | n/a | [003](003-random-cutoff-split-unk.md) |
| 004 | First 5-core run vs heuristics | done | 0.185 (v1 set; MCV 0.279) | [004](004-first-5core-run.md) |
| 005 | `<unk>` decision rule: abstain vs commit | done | 0.119 to 0.185 (v1 set) | [005](005-unk-decision-rule.md) |
| 006 | Canonical aspect values (normalizer v2) | done, champion | **0.182** (v2 set; 004 on v2: 0.161; MCV 0.265) | [006](006-value-normalisation.md) |
| 007 | Random-cutoff split (same length as 006) | done (rndcutoff registry v1) | **0.207** (v3-rndcutoff set; MCV 0.366) | [007](007-norm-random-cutoff.md) |
| 008 | One full epoch (on 007's data) | done, champion (rndcutoff registry v2) | **0.260** (v3-rndcutoff set; 007: 0.207; MCV 0.366) | [008](008-full-epoch.md) |
| 009 | Fixed-token batching (4,096 tokens per micro-batch) | done (13.1 h vs 20.5 h) | 0.251 (008: 0.260; MCV 0.366) | [009](009-token-batching.md) |
| 010 | Three epochs (cloud L4) | done (6.7 h on L4; champion v4) | 0.287 (ep1 0.265, ep2 0.286; 009: 0.251) | [010](010-three-epochs.md) |
| 011 | Clean category paths (cloud L4) | done (5.3 h on L4; champion v5) | 0.275 vs MCV 0.250 (MCV was 0.366 with leaky paths) | [011](011-clean-categories.md) |
| 012 | Category without copied feature bullets (v5) | done (4.8 h on L4; champion v6) | 0.264 vs MCV 0.228 on fixed20k (ep1 0.254, ep2 0.264); vs 011 on same users −0.004 [−0.008, +0.000] | [012](012-feature-category.md) |
| 013 | Item attributes on history events | prepared | pending | [013](013-history-attributes.md) |
| 014 | Short item description on history events | prepared | pending | [014](014-history-description.md) |

Mean F1 is only comparable **within one eval set**. A new data version (normalizer, split, eval
users) builds a new eval set, so 004's 0.185 on the v1 set and 006's 0.182 on the v2 set cannot
be compared: on the same v2 set 004 scores 0.161, and the gate promoted 006 on that comparison.
007 onwards use the `v3-rndcutoff` set (different users and cutoffs), so they are compared
with each other and with the heuristics on that set, not with 004/006.

## Engineering notes

System and architecture work that is not an experiment lives in [`engineering/`](engineering/), unnumbered:

- [Lineage, model registry, promotion gate and serving](engineering/mlops-lineage-registry.md)
- [Cloud training on GCP (Vertex AI)](../cloud/README.md): `da-cloud`, Spot GPUs, bucket layout, MLflow import

## Next steps

1. From 012 on, every experiment is scored on the frozen eval set `fixed20k` (same 20,000
   users and cutoffs for every data version). 012 (v5, general categories) is the baseline:
   DeepAffinity 0.264 vs MCV 0.228; its lead comes from repeat values, MCV is slightly ahead on
   new values. Running: 013 / 014 (item attributes and description on history events).
   Next: a copy mechanism / history-value features for repeat values (PMCV 0.81 vs DeepAffinity
   0.56 on brand repeats), and a GBDT candidate-ranker baseline.
2. Add a validation loss (held-out training users) to tell under-fitting from over-fitting.
3. `max_length` at the p99 history length (notebook "Choosing `max_length`" table), with token batching.
4. Try a larger `model.category_dim` (for example 256).
5. Then the SFT and prompted-LLM baselines and the ranking evaluation.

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
