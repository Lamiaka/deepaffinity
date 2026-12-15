import json

import pandas as pd

from deepaffinity.features import UNK, LabelSpace, Taxonomy, Vocab
from deepaffinity.preprocess.common import apply_taxonomy
from deepaffinity.preprocess.split import SplitSpec

BULLET = "Women > Dresses > Imported > Machine wash cold"


def test_cut_keeps_supported_prefixes_and_first_level():
    bought = [("Women > Dresses", f"dress {i}") for i in range(3)]
    bought += [(BULLET, "one item")] * 50 + [("Men > Ties", "tie")]  # best seller, one item
    tax = Taxonomy.build(bought, min_items=3)
    assert tax.cut(BULLET) == "Women > Dresses"  # item-specific levels dropped
    assert tax.cut("Women > Dresses") == "Women > Dresses"
    assert tax.cut("Men > Ties") == "Men"  # one item: only the first level survives
    assert tax.cut("Kids > Toys") == "Kids"  # unseen: first level kept, never empty
    assert tax.cut("") == ""
    assert tax.cut(tax.cut(BULLET)) == tax.cut(BULLET)  # idempotent (inference re-applies it)


def test_label_space_round_trip_with_and_without_taxonomy(tmp_path):
    vocabs = {"size": Vocab([UNK, "m"])}
    old = LabelSpace(Vocab(["women"]), vocabs, "v3")
    old.save(tmp_path / "old.json")
    assert "taxonomy" not in json.loads((tmp_path / "old.json").read_text())  # unchanged format
    assert LabelSpace.load(tmp_path / "old.json").cut_category(BULLET) == BULLET

    tax = Taxonomy.build([("Women > Dresses", f"d{i}") for i in range(3)], min_items=3)
    new = LabelSpace(Vocab(["women"]), vocabs, "v3", tax)
    new.save(tmp_path / "new.json")
    back = LabelSpace.load(tmp_path / "new.json")
    assert back.taxonomy == tax and back.cut_category(BULLET) == "Women > Dresses"


def test_taxonomy_is_learnt_from_training_users_only(tmp_path):
    split = SplitSpec(mode="random_cutoff", eval_user_frac=0.5, seed=1)
    users = [f"u{i}" for i in range(40)]
    evals = [u for u in users if split.is_eval_user(u)]
    trains = [u for u in users if not split.is_eval_user(u)]
    rows = [(u, 1, "purchase", f"item {u}", "Women > Dresses", "{}") for u in trains]
    # many eval-user items in a deep path must not make it part of the taxonomy
    rows += [(u, 1, "purchase", f"item {u}", BULLET, "{}") for u in evals]
    df = pd.DataFrame(rows, columns=["user_id", "ts", "event_type", "text", "category", "aspects"])
    out, stats = apply_taxonomy(df, split, min_items=2, path=tmp_path / "taxonomy.json")
    assert set(out.category) == {"Women > Dresses"}
    assert stats["categories_before"] == 2 and stats["categories_after"] == 1
    saved = Taxonomy.from_dict(json.loads((tmp_path / "taxonomy.json").read_text()))
    assert saved.cut(BULLET) == "Women > Dresses"
