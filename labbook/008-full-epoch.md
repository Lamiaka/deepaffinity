# 008: One full epoch

- **Date:** trained 2026-12-09 23:05 to 2026-12-10 18:35 on the M4 Pro (20.5 h incl. a pause during the day), evaluated 2026-12-10
- **Question:** does training on every history once (instead of 0.32 epoch) let DeepAffinity
  learn the category signal it missed so far (color collapsed to `black`, brand far below MCV)?
- **Hypothesis:** with a full epoch the category embeddings get trained, so color and brand
  answers become category-specific (many distinct answers instead of 4) and the gap to MCV
  shrinks; size stays ahead of the baselines.
- **Config:** `configs/fashion_5core_rndcutoff_1ep.yaml` = 007 plus `train.epochs: 1.0`
  (about 15.8k steps of 16 histories instead of 5,000), warmup 1,000. Same data version
  `v3-rndcutoff` and eval set as 007. Inherits 007's `gradient_checkpointing: false` and
  user batching (4 histories x 4 accumulation); token batching is 009.
- **MLflow run:** `fashion-smollm2-135m_v3_rndcutoff_1ep`

## Commands

```
# data: already built for 007 (same data version)
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep.yaml
#   interrupted? continue from the last resume point (at most ~1 h lost):
caffeinate -i da-train configs/fashion_5core_rndcutoff_1ep.yaml train.resume=true
da-evaluate configs/fashion_5core_rndcutoff_1ep.yaml checkpoint=checkpoints/fashion-smollm2-135m_v3_rndcutoff_1ep/final
da-gate configs/fashion_5core_rndcutoff_1ep.yaml       # candidate vs 007 (champion), same eval set
da-archive configs/fashion_5core_rndcutoff_1ep.yaml
```

## Notes

- One intended change vs 007 (length), with two side effects: the learning-rate schedule
  stretches with it (warm-up, then decay to zero at the last step, so 008 at step 5,000 is not
  007's end state), and **warm-up is 1,000 steps vs 250 in 007** (007 inherited 250 from 006's
  config). Similar share of the run (6% vs 5%), so likely a small effect; to check, evaluate
  `step-6000` (about 007's length) and compare with 007's 0.207.
- Compare loss curves with 007 in MLflow: same data and batch, so 008's first 5,000 steps
  should track 007's (different warmup and LR schedule length aside).
- Time: 15,787 steps x 4.44 s (benchmark b in 007) = about 19.5 h; 007's real speed (4.5 s/step over 6.3 h) gives about 20 h.
- Disk: a bundle every 2,000 steps (about 540 MB each, ~8 in total) plus `resume.pt`
  (about 1.6 GB, deleted when training finishes).

## Result

Same eval set as 007 (10,000 held-out users, ~6,400 examples per aspect at `h24h_w7d`), so the
numbers compare directly. Micro-F1, gold `<unk>` excluded. Baselines are unchanged from 007.

**`h24h_w7d` (paper setting), 007 → 008**

| Model | Brand | Size | Color | Mean |
|---|---|---|---|---|
| MCV | **0.504** | 0.222 | **0.371** | **0.366** |
| PMCV | 0.136 | 0.196 | 0.131 | 0.154 |
| MRV | 0.138 | 0.195 | 0.127 | 0.153 |
| DeepAffinity | 0.142 → 0.222 | 0.205 → **0.272** | 0.275 → 0.285 | 0.207 → 0.260 |
| DeepAffinity-abstain | 0.091 → 0.185 | 0.208 → 0.272 | 0.105 → 0.162 | 0.135 → 0.206 |

**Mean F1 across the target-policy grid, DeepAffinity 007 → 008** (MCV for reference)

| Policy | 007 | 008 | MCV |
|---|---|---|---|
| `h0_w7d` | 0.207 | 0.260 | 0.366 |
| `h24h_w7d` (paper) | 0.207 | **0.260** | 0.366 |
| `h7d_w7d` | 0.207 | 0.259 | 0.365 |
| `h30d_w30d` | 0.205 | 0.254 | 0.363 |
| `h24h_w7d_all` | 0.199 | 0.249 | 0.370 |
| `h24h_any` | 0.207 | 0.258 | 0.364 |

**Findings**

1. **Training length is the biggest lever so far**: 3.2x the steps (0.32 → 1 epoch) gives
   +0.053 mean F1 (+26% relative), consistently across all six policies. Far beyond the noise
   (standard error ~0.005 at ~6,400 examples per aspect).
2. **Size now beats every baseline**, MCV included (0.272 vs 0.222): the first aspect where
   DeepAffinity wins. Size is personal and category-dependent (shoe size vs dress size), which
   is what the category embedding plus history can model and MCV cannot.
3. **Brand improved most (+0.080) but is still far below MCV** (0.222 vs 0.504). The model is
   learning to repeat brands, slowly. Color barely moved (+0.010) and stays below MCV.
4. **Abstaining caught up partly** (0.135 → 0.206): the model is less often unsure, so its
   `<unk>` answers are rarer. Committing is still better.
5. Gap to MCV: 57% of MCV's mean F1 (007) → 71% (008).
6. Hypothesis partly confirmed: the gap shrank, but not via color; the distinct-answer count
   per aspect (collapse check) is still to be looked at in `predictions.parquet`.

**Learning curve** (DeepAffinity, `h24h_w7d`; mid-run checkpoints are at a high learning rate,
not annealed)

| Checkpoint | Steps | Brand | Size | Color | Mean |
|---|---|---|---|---|---|
| 007 final (warm-up 250, decayed to 0) | 5,000 | 0.142 | 0.205 | 0.275 | 0.207 |
| 008 `step-6000` (mid-run) | 6,000 | 0.180 | 0.230 | 0.279 | 0.230 |
| 008 final | ~15,800 | 0.222 | 0.272 | 0.285 | 0.260 |

008 at step 6,000, still at a high learning rate, already beats the finished 007 (0.230 vs
0.207), so the longer warm-up and stretched schedule did not hold 008 back; if anything they
helped. Brand and size keep rising to the end of the epoch, color has flattened.

**Next:** brand is still climbing, so (a) more epochs would likely help further: needs the
validation loss first (from epoch 2 the training loss stops being an honest signal); (b) 009
(token batching) gets this epoch in ~13 h instead of 19.5 h with the same maths; (c) the GBDT
candidate ranker (proposed 010) shows how much of MCV's brand edge a model that is *handed*
history counts can capture.
