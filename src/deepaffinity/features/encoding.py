"""History -> token ids with one [CLS] per event. The single encoder used by the training
shards, evaluation and the online Predictor."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from .schema import Event
from .text import CLS, TextFormat, event_to_string


@dataclass
class EncodedHistory:
    input_ids: list[int]
    cls_positions: list[int]  # one per kept event, in order
    first_event: int  # index in the original history of the first kept event

    @property
    def n_events(self) -> int:
        return len(self.cls_positions)


def encode_history(events: Sequence[Event], tokenizer, fmt: TextFormat) -> EncodedHistory:
    """When too long, the oldest events are dropped at event boundaries."""
    cls_id = tokenizer.convert_tokens_to_ids(CLS)
    pieces = [
        tokenizer(
            event_to_string(e, fmt.structured, fmt.history_aspects), add_special_tokens=False
        )["input_ids"][: fmt.max_length - 1]
        + [cls_id]
        for e in events
    ]
    total, start = 0, len(pieces)
    while start > 0 and total + len(pieces[start - 1]) <= fmt.max_length:
        start -= 1
        total += len(pieces[start])
    ids: list[int] = []
    pos: list[int] = []
    for p in pieces[start:]:
        ids.extend(p)
        pos.append(len(ids) - 1)
    return EncodedHistory(ids, pos, start)


def tokenizer_fingerprint(tokenizer) -> str:
    """Stable hash of the vocabulary + special tokens, to detect tokenizer mismatches."""
    payload = json.dumps(
        {
            "vocab": sorted(tokenizer.get_vocab().items()),
            "special": tokenizer.all_special_tokens,
            "pad": tokenizer.pad_token,
        },
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
