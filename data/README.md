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

One command runs all four preprocessing stages:

```bash
make preprocess CONFIG=configs/fashion_check.yaml
```

| Command | Code | What it does | Writes |
|---|---|---|---|
| `da-preprocess-common` | `preprocess/common.py`, `preprocess/sources/amazon.py` | Read raw `.json.gz`, collapse review copies across variants (keep only aspects all copies agree on), join metadata (title, brand, category), clean values, filter users | `common/events.parquet` |
| `da-preprocess-train` | `preprocess/train.py` | Training users only, cut at the training limit (`data.split`), select targets (one policy, 24h gap), build label vocabularies with `<unk>`, tokenize | `train/shards.parquet`, `train/labels.json` |
| `da-preprocess-eval` | `preprocess/eval.py` | Draw evaluation users and their cutoffs once (`eval/users.parquet`: global date or per-user random cutoff), build one test set per target policy; gold values outside the training vocabulary become `<unk>` | `eval/users.parquet`, `eval/<policy>/examples.parquet` |
| `da-preprocess-infer` | `preprocess/infer.py` | Histories up to a cutoff, no targets, for batch embeddings | `infer/histories.parquet` |

Order matters: common, then train (builds the vocabulary), then eval and infer.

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
| `category` | str | category path joined by ` > ` |
| `aspects` | str | JSON object, normalised lower-case values, e.g. `{"brand": "acme", "size": "m"}` |
