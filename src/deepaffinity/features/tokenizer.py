"""Tokenizer construction, shared by training preprocessing and model building."""

from __future__ import annotations

from transformers import AutoTokenizer

from .text import add_special_tokens


def build_tokenizer(model_cfg):
    name = model_cfg.get("tokenizer") or model_cfg.backbone
    if name == "tiny":
        from ..tiny_tokenizer import tiny_tokenizer

        tok = tiny_tokenizer()
    else:
        if not model_cfg.get("tokenizer"):  # backbone's own tokenizer, from the local folder
            from .backbone import ensure_backbone

            name = ensure_backbone(model_cfg)
        tok = AutoTokenizer.from_pretrained(name)
    add_special_tokens(tok)
    return tok


def text_format(model_cfg):
    from .text import TextFormat

    shown = model_cfg.get("history_aspects")
    return TextFormat(
        structured=bool(model_cfg.get("structured", True)),
        max_length=int(model_cfg.max_length),
        history_aspects=None if shown is None else tuple(shown),
    )
