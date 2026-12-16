import gzip
import json

from deepaffinity.preprocess.sources.amazon import load_2018


def _write(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_variant_copies_collapse_into_one_purchase(tmp_path):
    review = {"reviewerID": "u1", "unixReviewTime": 100, "reviewText": "Great", "summary": "5*"}
    _write(
        tmp_path / "r.json.gz",
        [
            {**review, "asin": "A1", "style": {"Size:": " M", "Color:": " Blue"}},
            {
                **review,
                "asin": "A2",
                "style": {"Size:": " L", "Color:": " Blue"},
            },  # copy, other size
            {
                **review,
                "asin": "A1",
                "unixReviewTime": 900,
                "style": {"Size:": " M"},
            },  # real repeat
        ],
    )
    _write(
        tmp_path / "m.json.gz",
        [
            {"asin": "A1", "title": "Tee", "brand": "Acme", "category": ["Clothing", "Tops"]},
            {"asin": "A2", "title": "Tee", "brand": "Acme", "category": ["Clothing", "Tops"]},
        ],
    )
    df = load_2018(
        str(tmp_path / "r.json.gz"),
        str(tmp_path / "m.json.gz"),
        {"Size:": "size", "Color:": "color"},
    )
    assert len(df) == 2  # the two copies became one purchase; the later review stays
    first = json.loads(df.sort_values("ts").aspects.iloc[0])
    assert first == {"brand": "Acme", "color": "Blue"}  # conflicting size dropped
    stats = df.attrs["source_stats"]
    assert stats["variant_copies_collapsed"] == 1
    assert stats["aspects_dropped_conflicting_copies"] == 1


def test_item_features_strip_category_and_become_context_aspects(tmp_path):
    bullets = ["60% Cotton/40% Polyester", "Imported", "Rubber sole", "Machine Wash", "Comfy fit"]
    _write(
        tmp_path / "r.json.gz",
        [{"reviewerID": "u1", "unixReviewTime": 1, "asin": "A1", "style": {"Size:": " M"}}],
    )
    meta = {
        "asin": "A1",
        "title": "Sneaker",
        "brand": "Acme",
        "category": ["Clothing", "Shoes", "Sneakers", *bullets],
        "feature": bullets,
    }
    _write(tmp_path / "m.json.gz", [meta])
    args = (str(tmp_path / "r.json.gz"), str(tmp_path / "m.json.gz"), {"Size:": "size"})

    old = load_2018(*args)  # default: exactly as before
    assert old.category.iloc[0].endswith("Machine Wash > Comfy fit")
    assert json.loads(old.aspects.iloc[0]) == {"brand": "Acme", "size": "M"}

    new = load_2018(*args, item_features=True)
    assert new.category.iloc[0] == "Clothing > Shoes > Sneakers"
    assert json.loads(new.aspects.iloc[0]) == {
        "brand": "Acme",
        "size": "M",
        "material": "cotton/polyester",
        "origin": "imported",
        "sole": "rubber",
        "care": "machine wash",
        "description": "Comfy fit",
    }
