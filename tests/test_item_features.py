from helpers import purchase

from deepaffinity.features import TextFormat, event_to_string
from deepaffinity.preprocess.sources.item_features import (
    extract_aspects,
    material,
    split_category,
)


def test_material_parsing():
    assert material("60% Cotton/40% Polyester") == "cotton/polyester"
    assert material("95% Rayon / 5% Spandex") == "rayon"  # fibres under 15% dropped
    assert material("100% Leather") == "leather"
    assert material("Cotton blend") == "cotton blend"
    assert material("100% UV protection") is None  # not a material
    assert material("Great for parties") is None


def test_extract_aspects_and_description_fallback():
    a = extract_aspects(["Lace-up closure", "Synthetic sole", "Made in USA", "Dry clean only"])
    assert a == {
        "closure": "lace-up",
        "sole": "synthetic",
        "origin": "made in usa",
        "care": "dry clean",
    }
    # no free-text bullet: the first description line is used, cut to the limit
    d = extract_aspects(["Imported"], ["A very long story " * 20], max_description_chars=30)
    assert d["origin"] == "imported" and len(d["description"]) <= 30


def test_split_category_drops_copied_bullets_and_what_follows():
    cat = ["Clothing", "Men", "Watches", "Quartz movement", "Indiglo", "Extra"]
    assert split_category(cat, ["Quartz movement", "Indiglo"]) == ["Clothing", "Men", "Watches"]
    assert split_category(cat, None) == cat
    assert split_category(["A", " B  "], []) == ["A", "B"]


def test_text_format_history_aspects():
    assert TextFormat().to_dict() == {"structured": True, "max_length": 1024}  # old hashes kept
    fmt = TextFormat(history_aspects=["brand", "material"])
    assert fmt.to_dict()["history_aspects"] == ["brand", "material"]
    assert TextFormat(**fmt.to_dict()) == fmt  # bundle round trip
    e = purchase(0, brand="acme", size="m", material="cotton")
    assert "material: cotton" in event_to_string(e)  # unset: every aspect, as before
    shown = event_to_string(e, aspects_shown=fmt.history_aspects)
    assert "brand: acme; material: cotton" in shown and "size" not in shown
