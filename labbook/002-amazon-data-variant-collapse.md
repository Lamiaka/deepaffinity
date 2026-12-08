# 002: Amazon 2018 as a stand-in for eBay, and the variant-copy collapse

- **Date:** 2026-12-05 to 2026-12-07
- **Question:** can public Amazon reviews supply DeepAffinity's input (timestamped purchases
  with brand, size and color in a category), and is the raw data clean enough to use?
- **Config:** `configs/fashion_check.yaml` (AMAZON_FASHION_5, format check), then
  `configs/fashion_5core.yaml` (Clothing, Shoes and Jewelry 5-core)

## Result

- Reviews work as a purchase proxy: `style` records the variant bought (size, color) and item
  metadata gives brand and category. No search queries, and reviews are a sparse sample of
  purchases.
- **Data bug:** the 2018 dumps copy one review onto every variant of a product. 86% of rows in
  AMAZON_FASHION_5 were such copies. Left in, they inflate histories and leak the target.
- **Fix (approved):** collapse copies sharing (user, time, review text, title) into one
  purchase; keep an aspect only if all copies agree.
- 5-core after the fix: 11,285,464 reviews read, 1,352,499 copies collapsed, 57,860
  conflicting aspect values dropped, 9,932,965 purchases. After filters and sampling: 300,000
  users, 2,375,757 events. Coverage: brand 58%, size 72%, color 80%.
- The old `jmcauley.ucsd.edu` host hangs; files come from
  `mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/` (see `data/README.md`).

## Learnings

- Count duplicates and per-field coverage on every new dataset before modelling.
- AMAZON_FASHION_5 is only a format check (about 30 users, brand coverage 3%).

## Next steps

- First full run on the 5-core file (004).
