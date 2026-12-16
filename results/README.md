# Results

Summary of the evaluated runs. Experiment details are in the [lab book](../labbook/README.md);
how to produce a run: [Run an experiment](../README.md#run-an-experiment).

## Run 012: category without copied feature bullets (current champion)

2026-12-16, lab book [012](../labbook/012-feature-category.md). Data version `v5-featcat`:
category levels that Amazon 2018 copied from the item's `feature` bullets are stripped (1,374
general categories). Scored on the frozen eval set **`fixed20k`** (20,000 held-out users, the
same for every data version from now on). Mean F1 `h24h_w7d`: **DeepAffinity 0.264** (brand
0.218, size 0.294, color 0.280) vs **MCV 0.228** (brand 0.196, size 0.200, color 0.287).
Against 011 on the same users, each on its own preprocessing: −0.004, 95% CI [−0.008, +0.000],
so no gain; promoted (champion v6) because v5 is the task definition from now on. The gate's
+0.005 scores 011 on v5 inputs it was not trained on. 4.8 h on one L4.

Numbers before 012 were measured on per-version random samples of 10k eval users and are not
comparable user-for-user across data versions (see lab book 012, Finding 1).

## Run 011: clean category paths

2026-12-16, lab book [011](../labbook/011-clean-categories.md). 010 on data version
`v4-cleancat`: category paths cut to the longest prefix under which >= 10 distinct items were
bought (Amazon 2018 appends product bullet points that identify single items). Mean F1
`h24h_w7d`: **DeepAffinity 0.275** (brand 0.241, size 0.296, color 0.288) vs **MCV 0.250**
(brand 0.248, size 0.198, color 0.303); +0.025, 95% CI [0.019, 0.031]. Promoted over 010
(0.268 on this eval set), champion v5. Earlier MCV numbers (0.366 in 007-010) and part of 010's
own 0.287 came from item-identifying category paths. 5.3 h on one L4.

## Run 010: three epochs (cloud L4)

2026-12-14, lab book [010](../labbook/010-three-epochs.md). 009 trained for 3 epochs on one Spot
L4 (6.7 h processing time). Mean F1 `h24h_w7d` **0.287** (brand 0.272,
size 0.297, color 0.292; abstain 0.253); per epoch 0.265 → 0.286 → 0.287. Promoted over 008
(+0.027), champion v4 of `deepaffinity-fashion_5core-rndcutoff`. MCV still leads (0.366), mostly
on brand (0.504).

Error analysis (lab book [010](../labbook/010-three-epochs.md#error-analysis-2026-12-14)): about a
third of the Amazon 2018 category paths end in product bullet points, which turns MCV into an
item lookup (brand F1 0.93-0.97 there). On categories with 100+ training purchases (~65% of
targets) DeepAffinity leads MCV 0.294 vs 0.253; MCV refit on cleaned categories scores 0.252
overall. 95% CI of the 010 − 008 delta: [+0.023, +0.032].

## Run 009: token batching

2026-12-11, lab book [009](../labbook/009-token-batching.md). 008 with micro-batches filled to
4,096 tokens of similar-length histories (~24 histories per step, 10,513 steps) instead of 4
random histories (16 per step, 15,787 steps). **13.1 h instead of 20.5 h**; mean F1 `h24h_w7d`
**0.251** vs 008's 0.260 (brand 0.211, size 0.259, color 0.283): a small but consistent loss,
likely from 33% fewer optimizer updates at the same learning rate.

## Run 008: one full epoch

2026-12-10, lab book [008](../labbook/008-full-epoch.md). 007's config and data, trained for one
full epoch (15.8k steps x 16 histories, ~19.5 h on the M4 Pro) instead of 0.32 epoch. Same eval
set as 007, so directly comparable. Gate: promoted over 007 (+0.052), champion of
`deepaffinity-fashion_5core-rndcutoff` (v2).

| Model, `h24h_w7d` | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | **0.504** | 0.222 | **0.371** | **0.366** |
| PMCV | 0.136 | 0.196 | 0.131 | 0.154 |
| MRV | 0.138 | 0.195 | 0.127 | 0.153 |
| DeepAffinity 007 (0.32 epoch) | 0.142 | 0.205 | 0.275 | 0.207 |
| DeepAffinity 008 (1 epoch) | 0.222 | **0.272** | 0.285 | 0.260 |
| DeepAffinity-abstain 008 | 0.185 | 0.272 | 0.162 | 0.206 |

+0.053 mean F1 from training longer, consistent across all policies (0.249 to 0.260).
DeepAffinity now beats every baseline on size; brand and color remain below MCV.

## Run 007: random-cutoff split

2026-12-09, lab book [007](../labbook/007-norm-random-cutoff.md). Same model and training length
as 006 (5,000 steps x 16 histories), new data version `v3-rndcutoff`: 10% of users held out,
one random cutoff each; 10,000 eval users, ~6,400 examples per aspect. Registry:
`deepaffinity-fashion_5core-rndcutoff` (its own name: 006 trained on these eval users).
Not comparable with 004/006 numbers (different eval set).

| Model, `h24h_w7d` | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | **0.504** | **0.222** | **0.371** | **0.366** |
| PMCV | 0.136 | 0.196 | 0.131 | 0.154 |
| MRV | 0.138 | 0.195 | 0.127 | 0.153 |
| DeepAffinity | 0.142 | 0.205 | 0.275 | 0.207 |
| DeepAffinity-abstain | 0.091 | 0.208 | 0.105 | 0.135 |

Other policies give the same picture (DeepAffinity 0.199 to 0.207, MCV 0.363 to 0.370);
`h0_w7d` and `h24h_w7d` are practically the same set (day-resolution timestamps, see the lab
book). DeepAffinity beats PMCV/MRV but trails MCV, almost entirely on brand.

**006 vs 007 on a shared eval set** (`configs/compare_006_007.yaml`: 007's held-out users,
cutoffs after 2018-07-01, ~1,140 examples per aspect; neither model saw the targets):
DeepAffinity 006 0.120 / 0.233 / 0.219, mean 0.191; 007 0.138 / 0.219 / 0.221, mean 0.193;
MCV 0.272. No real difference: the split changes the evaluation, not the model.

## Run 006: canonical aspect values (champion of `deepaffinity-fashion_5core`)

2026-12-09, lab book [006](../labbook/006-value-normalisation.md), evidence
[2026-12-09_fashion-smollm2-135m_norm/](2026-12-09_fashion-smollm2-135m_norm/). Same data,
model and training as run 004; the only change is `data.normalizer: v2` (xl = x-large,
`8 b(m) us` = 8, `black suede` = black, ...). Registry: `deepaffinity-fashion_5core` v1,
alias `champion`.

**Same eval set, run 004 vs run 006** (`da-gate`: the old model's answers mapped to v2 values)

| DeepAffinity, policy | Brand | Size | Color | Mean |
|---|---|---|---|---|
| `h24h_w7d` (paper) | 0.151 → 0.129 | **0.151 → 0.236** | 0.182 → 0.182 | 0.161 → **0.182** |
| `h24h_any` | 0.125 → 0.123 | **0.166 → 0.237** | 0.209 → 0.209 | 0.167 → **0.190** |
| `h30d_w30d` | 0.131 → 0.117 | **0.161 → 0.246** | 0.225 → 0.225 | 0.173 → **0.196** |

Gate decision: promote (+0.021 mean F1 on `h24h_w7d`, threshold 0.005).

**All models on the v2 eval set, per aspect (brand / size / color, mean)**

| Model | `h24h_w7d` | `h24h_any` |
|---|---|---|
| MCV | 0.376 / 0.208 / 0.211, **0.265** | 0.381 / 0.199 / 0.259, **0.280** |
| PMCV | 0.035 / 0.223 / 0.102, 0.120 | 0.056 / 0.201 / 0.109, 0.122 |
| MRV | 0.012 / 0.216 / 0.150, 0.126 | 0.052 / 0.195 / 0.092, 0.113 |
| DeepAffinity | 0.129 / **0.236** / 0.182, 0.182 | 0.123 / **0.237** / 0.209, 0.190 |
| DeepAffinity-abstain | 0.088 / 0.232 / 0.070, 0.130 | 0.074 / 0.246 / 0.060, 0.127 |

**Mean F1 across the target-policy grid** (v2 eval set, same 1,000 eval users)

| Policy | Examples per aspect | MCV | PMCV | MRV | DeepAffinity | DeepAffinity-abstain |
|---|---|---|---|---|---|---|
| `h0_w7d` | ~82 | 0.249 | 0.117 | 0.117 | 0.171 | 0.126 |
| `h24h_w7d` (paper) | ~92 | 0.265 | 0.120 | 0.126 | 0.182 | 0.130 |
| `h7d_w7d` | ~164 | 0.292 | 0.121 | 0.116 | 0.189 | 0.132 |
| `h30d_w30d` | ~507 | 0.285 | 0.126 | 0.114 | 0.196 | 0.131 |
| `h24h_w7d_all` | ~119 | 0.268 | 0.130 | 0.120 | 0.186 | 0.123 |
| `h24h_any` | ~609 | 0.280 | 0.122 | 0.113 | 0.190 | 0.127 |

**Training:** 5,000 steps x 16 histories, as run 004; about 10 h on the M4 Pro (7 s/step).
Loss 5.6 → 4.1 (not comparable with run 004's: the label space is smaller).

## Run 004: first 5-core run

2026-12-08, lab book [004](../labbook/004-first-5core-run.md): Amazon 2018 Clothing, Shoes and Jewelry 5-core, temporal split at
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

- **Canonical values help size a lot, and only size** (run 006). Merging spellings lifts
  DeepAffinity size F1 from 0.15 to 0.24 on the same eval set, and the history baselines even
  more (PMCV and MRV size about 0.13 to 0.22). Brand and color are unchanged for the model.
- **Comparing runs needs the same eval set.** Scored on their own eval sets, runs 004 and 006
  look equal (0.185 vs 0.182 mean); on the same set 006 is +0.021. The normaliser also changes
  the eval set (MCV color 0.30 to 0.26 on `h24h_any`), which hid the gain.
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
