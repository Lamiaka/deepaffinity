# Results

Summary of the evaluated runs. Experiment details are in the [lab book](../labbook/README.md);
how to produce a run: [Run an experiment](../README.md#run-an-experiment).

## Latest results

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

## Evidence folders

One folder per evaluated run, committed so results are reviewable without the data or
checkpoints (both are gitignored). Each holds:

- `results.json`: `da-evaluate` output (micro-F1, precision, recall per policy, model, aspect)
- `manifests/`: the preprocessing manifests the run used (config hashes, counts, coverage)
- `bundle.json`: the model bundle's metadata (text format, tokenizer fingerprint)
- `params.csv`, `train_metrics.csv`: the MLflow run's parameters and loss / lr curve
- `model_lineage.json`, `eval_lineage.json`, `config.yaml`, `gate_report.json`, `summary.json`:
  git commit, data hashes, resolved config, registry version and gate decision (newer runs)

Create a folder with `da-archive configs/<experiment>.yaml` after `da-evaluate` (and `da-gate`).
