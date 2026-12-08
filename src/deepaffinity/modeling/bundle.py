"""Model bundle: everything inference needs to reproduce training's input exactly.

<dir>/backbone/       backbone weights + tokenizer (with special tokens)
<dir>/heads.pt        category embedding + aspect heads
<dir>/labels.json     label space from training preprocessing
<dir>/bundle.json     text format, tokenizer fingerprint, training-data manifest
<dir>/lineage.json    git commit, resolved-config hash, data manifests + hashes, run id
<dir>/config.yaml     the fully resolved training config
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from ..features import LabelSpace, TextFormat
from ..features.encoding import tokenizer_fingerprint
from .model import DeepAffinity

BUNDLE_VERSION = 1


def save_bundle(
    path: str | Path,
    model: DeepAffinity,
    tokenizer,
    labels: LabelSpace,
    fmt: TextFormat,
    train_manifest: dict | None = None,
    lineage: dict | None = None,
    config_text: str | None = None,
) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(path / "backbone")
    tokenizer.save_pretrained(path / "backbone")
    torch.save(
        {"category_emb": model.category_emb.state_dict(), "heads": model.heads.state_dict()},
        path / "heads.pt",
    )
    labels.save(path / "labels.json")
    (path / "bundle.json").write_text(
        json.dumps(
            {
                "bundle_version": BUNDLE_VERSION,
                "category_dim": model.category_emb.embedding_dim,
                "text_format": fmt.to_dict(),
                "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
                "train_manifest": train_manifest or {},
            },
            indent=1,
            default=str,
        )
    )
    if lineage is not None:
        (path / "lineage.json").write_text(json.dumps(lineage, indent=1, default=str))
    if config_text is not None:
        (path / "config.yaml").write_text(config_text)


def resolve_bundle_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    repo, _, rev = str(path).partition("@")
    return Path(snapshot_download(repo, revision=rev or None))


def load_bundle(path: str | Path, device: str | torch.device = "cpu"):
    """Returns (model, tokenizer, labels, fmt, meta).

    `path` may be a local dir, a Hub repo id, or `repo_id@revision` (a pinned Hub commit)."""
    path = resolve_bundle_path(path)
    meta = json.loads((path / "bundle.json").read_text())
    labels = LabelSpace.load(path / "labels.json")
    tok = AutoTokenizer.from_pretrained(path / "backbone")
    if tokenizer_fingerprint(tok) != meta["tokenizer_fingerprint"]:
        raise ValueError("tokenizer in bundle does not match the one it was trained with")
    backbone = AutoModel.from_pretrained(path / "backbone")
    model = DeepAffinity(
        backbone,
        len(labels.categories),
        {a: len(v) for a, v in labels.aspects.items()},
        meta["category_dim"],
    )
    state = torch.load(path / "heads.pt", map_location="cpu")
    model.category_emb.load_state_dict(state["category_emb"])
    model.heads.load_state_dict(state["heads"])
    return model.to(device).eval(), tok, labels, TextFormat(**meta["text_format"]), meta
