# Data

Everything in `data/` is ignored by git except this file. Raw downloads go in `data/raw/`,
pipeline outputs in `data/processed/`.

## Raw data

Amazon Review Data (2018), https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/
(the old `jmcauley.ucsd.edu` host hangs; files are served from `mcauleylab.ucsd.edu`).

```bash
cd data/raw
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2
# quick format check (tiny: ~400 users)
curl -L -O $BASE/categoryFilesSmall/AMAZON_FASHION_5.json.gz
curl -L -O $BASE/metaFiles2/meta_AMAZON_FASHION.json.gz
# Fashion replica
curl -L -O $BASE/categoryFilesSmall/Clothing_Shoes_and_Jewelry_5.json.gz   # 5-core subset
curl -L -O $BASE/metaFiles2/meta_Clothing_Shoes_and_Jewelry.json.gz
curl -L -O $BASE/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz          # all 32M reviews
```

Reviews stand in for purchases (97% are `verified`); the per-review `style` field holds the
size and colour bought. There are no search queries. The dumps copy one review across the
variants of an article; the loader collapses those copies into one purchase (see below).

All-categories replica: Amazon Reviews 2023, https://amazon-reviews-2023.github.io/
(Hugging Face: `McAuley-Lab/Amazon-Reviews-2023`).

## Transformation

One command runs all three preprocessing stages:

```bash
make preprocess CONFIG=configs/fashion_check.yaml
```

| Command | Code | What it does | Writes |
|---|---|---|---|
| `da-preprocess-common` | `preprocess/common.py`, `preprocess/sources/amazon.py` | Read raw `.json.gz`, collapse review copies across variants (keep only aspects all copies agree on), join metadata (title, brand, category), clean values, filter users | `common/events.parquet` |
| `da-preprocess-train` | `preprocess/train.py` | Training users only, cut at the training limit (`data.split`), select targets (one policy, 24h gap), build label vocabularies with `<unk>`, tokenize | `train/shards.parquet`, `train/labels.json` |
| `da-preprocess-eval` | `preprocess/eval.py` | Draw evaluation users and their cutoffs once (`eval/users.parquet`: global date or per-user random cutoff), build one test set per target policy; gold values outside the training vocabulary become `<unk>` | `eval/users.parquet`, `eval/<policy>/examples.parquet` |

Order matters: common, then train (builds the vocabulary), then eval. Batch embeddings
(`da-embed`) read `common/events.parquet` directly, so they need no stage of their own.

Outputs go to `data/processed/<data.name>/<data.version>/`. Every stage writes a
`manifest.json` with its config hash, git SHA and counts; check `common/manifest.json`
(aspect coverage, collapsed copies, dropped aspects) before training.

Without installing the package, use `python -m deepaffinity.preprocess.common <config>`, and
the same pattern for the other stages. The train stage downloads the tokenizer from Hugging
Face on first use.

## Event table schema (`common/events.parquet`)

| Column | Type | Notes |
|---|---|---|
| `user_id` | str | |
| `ts` | int | unix seconds (Amazon 2018 is day-granular) |
| `event_type` | str | `purchase` or `query` |
| `text` | str | item title or query, max 200 chars |
| `category` | str | category path joined by ` > `; with `data.category_min_items` cut to the learnt taxonomy (`common/taxonomy.json`, lab book 011): Amazon 2018 paths often end in product bullet points that identify single items |
| `aspects` | str | JSON object, normalised lower-case values, e.g. `{"brand": "acme", "size": "m"}`. Target aspects (`data.aspects`) are predicted; with `data.item_features` the events also carry context aspects (`data.context_aspects`: material, sole, closure, care, origin, description) taken from the metadata `feature` bullets, shown on history events only if listed in `model.history_aspects` (lab book 012-014) |

## Task definition

How the raw events become training and evaluation examples. These choices define the task,
so they live in preprocessing only.

* **Train/eval split** (`preprocess/split.py`, `data.split.mode`): `temporal` (paper: one
  global date `data.split_ts`) or `random_cutoff` (a seeded share of users is held out and
  never trained on; each held-out user gets their own random cutoff; optional
  `max_cutoff_ts` caps training at a date and puts all cutoffs after it).
* **Evaluation users**: by default `da-preprocess-eval` samples `preprocess.eval_max_users`
  held-out users with `random.sample`. That picks list positions, so a data version with a few
  events more or less gets a mostly different sample (v4-cleancat and v5-featcat share only
  37% of their eval users). To compare data versions on the same users, draw a **frozen eval
  set** once with `da-eval-set <config> name=fixed20k max_users=20000` (held-out users ranked
  by a per-user hash, usual per-user cutoffs; written to `data/eval_sets/fixed20k.parquet` +
  `.json`, committed to git) and set `preprocess.eval_set: fixed20k`. The eval stage then
  writes to `eval/set-fixed20k/` next to the version's own sample, so nothing is overwritten.
  Since 012 every experiment uses `fixed20k`.
* **Unknown values**: every aspect vocabulary starts with `<unk>`. Rare or unseen values are
  trained as `<unk>`; at evaluation, predicting `<unk>` is an abstention, the main F1 uses
  in-vocabulary targets (paper-comparable) and `gold_unk_rate` / `f1_incl_unk` report the rest.

### Target policies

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
