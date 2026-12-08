import json

import pytest
import torch
from helpers import TINY_MODEL

from deepaffinity.features import IGNORE, LabelSpace, TextFormat, Vocab
from deepaffinity.modeling import build_model, load_bundle, save_bundle

LABELS = LabelSpace(
    Vocab(["shoes", "tops"]), {"size": Vocab(["s", "m", "l"]), "color": Vocab(["red", "blue"])}
)


def batch(vocab):
    torch.manual_seed(0)
    ids = torch.randint(0, vocab, (2, 20))
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "cls_positions": torch.tensor([[4, 9, 19], [3, 8, 0]]),
        "categories": torch.ones(2, 3, 2, dtype=torch.long),
        "labels": torch.tensor(
            [[[0, 1], [2, IGNORE], [1, 0]], [[IGNORE, IGNORE], [0, 1], [IGNORE, IGNORE]]]
        ),
    }


def test_forward_backward(tok):
    model = build_model(TINY_MODEL, tok, LABELS)
    out = model(**batch(len(tok)))
    assert out["logits"]["size"].shape == (2, 3, 3)
    out["loss"].backward()
    assert model.heads["size"].weight.grad is not None


def test_causal_no_leakage(tok):
    """Tokens after a [CLS] must not change that [CLS]'s embedding."""
    model = build_model(TINY_MODEL, tok, LABELS).eval()
    b = batch(len(tok))
    e1 = model.affinity_embeddings(b["input_ids"], b["attention_mask"], b["cls_positions"])
    ids2 = b["input_ids"].clone()
    ids2[0, 10:] = 7
    e2 = model.affinity_embeddings(ids2, b["attention_mask"], b["cls_positions"])
    assert torch.allclose(e1[0, :2], e2[0, :2], atol=1e-5)
    assert not torch.allclose(e1[0, 2], e2[0, 2])


def test_bundle_roundtrip(tok, tmp_path):
    model = build_model(TINY_MODEL, tok, LABELS).eval()
    fmt = TextFormat(max_length=128)
    save_bundle(tmp_path, model, tok, LABELS, fmt, lineage={"git": {"sha": "abc"}})
    model2, _, labels2, fmt2, meta = load_bundle(tmp_path)
    b = batch(len(tok))
    b.pop("labels")
    assert torch.allclose(model(**b)["logits"]["color"], model2(**b)["logits"]["color"], atol=1e-5)
    assert labels2.aspect_names == ["size", "color"] and fmt2 == fmt
    assert "train_manifest" not in meta  # data lineage lives in lineage.json only
    assert json.loads((tmp_path / "lineage.json").read_text())["git"]["sha"] == "abc"


def test_bundle_rejects_tampered_tokenizer(tok, tmp_path):
    import json

    save_bundle(tmp_path, build_model(TINY_MODEL, tok, LABELS), tok, LABELS, TextFormat())
    meta = json.loads((tmp_path / "bundle.json").read_text())
    meta["tokenizer_fingerprint"] = "0" * 16
    (tmp_path / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_bundle(tmp_path)
