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
    # aspects shown on history events, in this order of keys (None = every aspect the event
    # has, the behaviour before context aspects existed)
    history_aspects: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.history_aspects is not None:
            object.__setattr__(self, "history_aspects", tuple(self.history_aspects))

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.history_aspects is None:  # keeps formats (and hashes) of older bundles/shards
            del d["history_aspects"]
        else:
            d["history_aspects"] = list(self.history_aspects)
        return d


def event_to_string(
    event: Event, structured: bool = True, aspects_shown: tuple[str, ...] | None = None
) -> str:
    items = sorted(event.aspects.items())
    if aspects_shown is not None:
        items = [(k, v) for k, v in items if k in aspects_shown]
    aspects = "; ".join(f"{k}: {v}" for k, v in items)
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
