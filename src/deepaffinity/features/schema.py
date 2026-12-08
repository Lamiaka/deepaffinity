"""Event: one user activity (a purchase, or a search query when the data has them)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

PURCHASE = "purchase"
QUERY = "query"
EVENT_TYPES = (PURCHASE, QUERY)


@dataclass(frozen=True)
class Event:
    ts: int  # unix seconds
    event_type: str  # PURCHASE or QUERY
    text: str  # item title or query string
    category: str  # category path, levels joined by " > "
    aspects: dict[str, str] = field(default_factory=dict)

    @property
    def is_purchase(self) -> bool:
        return self.event_type == PURCHASE

    def to_record(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "event_type": self.event_type,
            "text": self.text,
            "category": self.category,
            "aspects": dict(self.aspects),
        }


def events_from_records(records: Iterable[Mapping[str, Any]]) -> list[Event]:
    """Build time-sorted Events from dicts (e.g. a JSON request or a DataFrame's rows).
    `aspects` may be a dict or a JSON string."""
    out = []
    for r in records:
        aspects = r.get("aspects") or {}
        if isinstance(aspects, str):
            aspects = json.loads(aspects)
        out.append(
            Event(
                int(r["ts"]),
                r.get("event_type", PURCHASE),
                r.get("text", ""),
                r.get("category", ""),
                dict(aspects),
            )
        )
    return sorted(out, key=lambda e: e.ts)


def parent_categories(category: str) -> list[str]:
    """'A > B > C' -> ['A > B > C', 'A > B', 'A'] (most to least specific)."""
    parts = [p.strip() for p in category.split(">") if p.strip()]
    return [" > ".join(parts[:i]) for i in range(len(parts), 0, -1)]
