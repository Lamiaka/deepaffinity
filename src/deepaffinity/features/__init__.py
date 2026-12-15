"""Shared feature code: everything training AND inference must agree on.

Nothing in here knows about targets, labels selection or splits; that lives in preprocess/.
"""

from .encoding import EncodedHistory, encode_history
from .normalize import NORMALIZERS, canonical_value, clean_event, normalise_value
from .schema import PURCHASE, QUERY, Event, events_from_records, parent_categories
from .taxonomy import Taxonomy
from .text import CLS, SPECIAL_TOKENS, TextFormat, add_special_tokens, event_to_string
from .vocab import IGNORE, UNK, LabelSpace, Vocab

__all__ = [
    "CLS",
    "NORMALIZERS",
    "IGNORE",
    "PURCHASE",
    "QUERY",
    "SPECIAL_TOKENS",
    "EncodedHistory",
    "Event",
    "LabelSpace",
    "UNK",
    "Taxonomy",
    "TextFormat",
    "Vocab",
    "add_special_tokens",
    "canonical_value",
    "clean_event",
    "encode_history",
    "event_to_string",
    "events_from_records",
    "normalise_value",
    "parent_categories",
]
