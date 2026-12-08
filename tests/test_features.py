from helpers import purchase

from deepaffinity.features import (
    CLS,
    Event,
    LabelSpace,
    TextFormat,
    Vocab,
    clean_event,
    encode_history,
    event_to_string,
    events_from_records,
)


def test_structured_string_has_markers():
    s = event_to_string(purchase(0, brand="acme", size="m"))
    assert s.startswith("[ITEM_START][TITLE_START]acme dress[TITLE_END]")
    assert "[ASPECT_START]brand: acme; size: m[ASPECT_END]" in s


def test_plain_ablation_has_no_markers():
    assert "[" not in event_to_string(purchase(0, brand="acme"), structured=False)


def test_one_cls_per_event(tok):
    enc = encode_history([purchase(i) for i in range(5)], tok, TextFormat(max_length=4096))
    cls_id = tok.convert_tokens_to_ids(CLS)
    assert enc.first_event == 0 and enc.n_events == 5
    assert all(enc.input_ids[p] == cls_id for p in enc.cls_positions)
    assert enc.cls_positions[-1] == len(enc.input_ids) - 1


def test_truncation_keeps_most_recent_events(tok):
    events = [purchase(i, text=f"item {i}") for i in range(50)]
    enc = encode_history(events, tok, TextFormat(max_length=120))
    assert len(enc.input_ids) <= 120
    assert enc.first_event > 0 and enc.first_event + enc.n_events == 50


def test_clean_event_is_idempotent_and_filters_aspects():
    raw = Event(5, "purchase", "  Nike   Air ", "Shoes >  Men ", {"Size:": " 10 ", "Width": "D"})
    once = clean_event(raw, ["size"])
    assert once.aspects == {"size": "10"} and once.category == "Shoes > Men"
    assert clean_event(once, ["size"]) == once


def test_records_round_trip():
    e = purchase(3, brand="acme")
    assert events_from_records([e.to_record()]) == [e]


def test_category_id_backs_off_to_known_ancestor():
    labels = LabelSpace(Vocab(["shoes", "shoes > men"]), {})
    assert labels.category_id("Shoes > Men > Boots") == 2  # 'shoes > men' (+1)
    assert labels.category_id("Toys") == 0


def test_ensure_backbone_uses_existing_folder(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from deepaffinity.features import backbone

    for f in backbone.REQUIRED:
        (tmp_path / f).write_text("{}")
    cfg = OmegaConf.create({"backbone": str(tmp_path), "backbone_hub_id": "org/model"})
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **k: (_ for _ in ()).throw(AssertionError("no download")),
    )
    assert backbone.ensure_backbone(cfg) == str(tmp_path)


def test_ensure_backbone_downloads_when_missing(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from deepaffinity.features import backbone

    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: calls.append(k))
    cfg = OmegaConf.create({"backbone": str(tmp_path / "m"), "backbone_hub_id": "org/model"})
    assert backbone.ensure_backbone(cfg) == str(tmp_path / "m")
    assert calls[0]["repo_id"] == "org/model" and calls[0]["local_dir"] == str(tmp_path / "m")


def test_normalizer_v2_merges_spellings():
    from deepaffinity.features import canonical_value

    same = {
        "size": [
            ["XXL", "XX-Large", "extra extra large", "2X-Large (9)", "xxl(us10-12)"],
            ["8 B(M) US", "8 M US", "8"],
            ["Large Tall", "large tall"],
        ],
        "color": [
            ["Gray", "grey", "Heather Grey"],
            ["Black", "Black/Black", "Black Suede"],
            ["Multicolor", "multi", "Assorted"],
        ],
        "brand": [["Hanes", "byhanes"], ["Hatbutik.", "hatbutik"]],
    }
    for aspect, groups in same.items():
        for group in groups:
            assert len({canonical_value(aspect, v, "v2") for v in group}) == 1, group
    # genuinely different values stay apart
    assert canonical_value("size", "2x", "v2") != canonical_value("size", "xxl", "v2")
    assert canonical_value("size", "xl tall", "v2") != canonical_value("size", "xl", "v2")
    assert canonical_value("size", "9 2E US", "v2") != canonical_value("size", "9", "v2")
    # v1 is the old behaviour: lowercase and trim only
    assert canonical_value("size", "  X-Large ", "v1") == "x-large"


def test_label_space_keeps_its_normalizer(tmp_path):
    from deepaffinity.features import LabelSpace, Vocab

    ls = LabelSpace(Vocab(["a"]), {"size": Vocab(["<unk>", "xl"])}, "v2")
    assert ls.aspects["size"].canonical("X-Large") == "xl"
    ls.save(tmp_path / "labels.json")
    back = LabelSpace.load(tmp_path / "labels.json")
    assert back.normalizer == "v2" and back.aspects["size"].canonical("x-large") == "xl"
    old = LabelSpace(Vocab(["a"]), {"size": Vocab(["<unk>", "xl"])})
    assert old.aspects["size"].canonical("x-large") == "<unk>"  # v1 bundles unchanged


def test_normalizer_v3_keeps_brands_starting_with_by():
    from deepaffinity.features import canonical_value

    assert canonical_value("brand", "Byredo", "v2") == "redo"  # v2 frozen as built
    assert canonical_value("brand", "Byredo", "v3") == "byredo"
    for v in ("X-Large", "Black Suede/Black", "8 B(M) US", "Nike."):
        for aspect in ("size", "color", "brand"):
            v3 = canonical_value(aspect, v, "v3")
            assert canonical_value(aspect, v3, "v3") == v3  # idempotent
    assert canonical_value("size", "X-Large", "v3") == canonical_value("size", "X-Large", "v2")
