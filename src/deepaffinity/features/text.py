"""User stringification (paper section 3): structured text per event, closed by [CLS]."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .schema import Event

ITEM_START, ITEM_END = "[ITEM_START]", "[ITEM_END]"
QUERY_START, QUERY_END = "[QUERY_START]", "[QUERY_END]"
TITLE_START, TITLE_END = "[TITLE_START]", "[TITLE_END]"
ASPECT_START, ASPECT_END = "[ASPECT_START]", "[ASPECT_END]"
CAT_START, CAT_END = "[CAT_START]", "[CAT_END]"
CLS = "[CLS]"

SPECIAL_TOKENS = [
    ITEM_START,
    ITEM_END,
    QUERY_START,
    QUERY_END,
    TITLE_START,
    TITLE_END,
    ASPECT_START,
    ASPECT_END,
    CAT_START,
    CAT_END,
    CLS,
]


@dataclass(frozen=True)
class TextFormat:
    """Everything that decides the model's input. Saved in every shard manifest and model
    bundle; training refuses data built with a different format."""

    structured: bool = True  # False = plain-text ablation
    max_length: int = 1024

    def to_dict(self) -> dict:
        return asdict(self)


def event_to_string(event: Event, structured: bool = True) -> str:
    aspects = "; ".join(f"{k}: {v}" for k, v in sorted(event.aspects.items()))
    if not structured:
        verb = "bought" if event.is_purchase else "searched for"
        tail = f" ({aspects})" if aspects else ""
        return f"User {verb} {event.text} in {event.category}{tail}. "
    start, end = (ITEM_START, ITEM_END) if event.is_purchase else (QUERY_START, QUERY_END)
    return (
        f"{start}{TITLE_START}{event.text}{TITLE_END}"
        f"{ASPECT_START}{aspects}{ASPECT_END}"
        f"{CAT_START}{event.category}{CAT_END}{end}"
    )


def add_special_tokens(tokenizer) -> int:
    """Register structure tokens (idempotent). Resize model embeddings afterwards."""
    added = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return added
