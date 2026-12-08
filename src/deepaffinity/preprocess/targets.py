"""Target selection: which future purchase is the label for a history.

Used by training preprocessing (one fixed policy) and evaluation preprocessing (a grid).
Inference never selects targets.

For a history ending at event time t, the eligible targets are purchases with the aspect
whose time lies in [start, end):
  training   start = t + horizon,                  end = min(limit, start + window)
  evaluation start = max(cutoff, t_last + horizon), end = cutoff + horizon + window
`limit` is the training limit and `cutoff` the evaluation user's cutoff (see split.py).
The horizon (24h in the paper) separates long-term preference from session intent.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from ..features import Event

HOUR = 3600
DAY = 24 * HOUR


@dataclass(frozen=True)
class TargetPolicy:
    name: str = "h24h"
    horizon_hours: float = 24
    window_days: float | None = None  # None: unbounded (up to the split for training)
    selection: str = "first"  # "first" purchase in range, or "all" purchases (eval only)
    min_history: int = 1  # minimum number of history events

    def __post_init__(self) -> None:
        if self.selection not in ("first", "all"):
            raise ValueError(f"selection must be 'first' or 'all', got {self.selection!r}")

    @property
    def horizon_s(self) -> int:
        return int(self.horizon_hours * HOUR)

    @property
    def window_s(self) -> int | None:
        return None if self.window_days is None else int(self.window_days * DAY)

    @classmethod
    def from_cfg(cls, d) -> TargetPolicy:
        return cls(**dict(d))


@dataclass(frozen=True)
class Target:
    event_index: int  # index of the last history event
    aspect: str
    value: str
    category: str
    ts: int


class _Purchases:
    def __init__(self, events: Sequence[Event]) -> None:
        self.items = [(e.ts, i) for i, e in enumerate(events) if e.is_purchase]
        self.ts = [t for t, _ in self.items]

    def in_range(self, start: int, end: int | None):
        lo = bisect.bisect_left(self.ts, start)
        hi = len(self.ts) if end is None else bisect.bisect_left(self.ts, end)
        return self.items[lo:hi]


def _pick(events, purchases, k, aspect, start, end, selection) -> list[Target]:
    out = []
    for t, j in purchases.in_range(start, end):
        value = events[j].aspects.get(aspect)
        if value:
            out.append(Target(k, aspect, value, events[j].category, t))
            if selection == "first":
                break
    return out


def training_targets(
    events: Sequence[Event], aspects: Sequence[str], policy: TargetPolicy, limit_ts: int
) -> list[Target]:
    """Targets at every history position k, all strictly before limit_ts. `events` must be the
    full time-sorted history; only events before limit_ts are used as history."""
    if policy.selection != "first":
        raise ValueError("training supports selection='first' only (one label per position)")
    purchases = _Purchases(events)
    out: list[Target] = []
    for k, ev in enumerate(events):
        if ev.ts >= limit_ts:
            break
        if k + 1 < policy.min_history:
            continue
        start = ev.ts + policy.horizon_s
        end = limit_ts if policy.window_s is None else min(limit_ts, start + policy.window_s)
        if start >= end:
            continue
        for a in aspects:
            out.extend(_pick(events, purchases, k, a, start, end, "first"))
    return out


def evaluation_targets(
    events: Sequence[Event], aspects: Sequence[str], policy: TargetPolicy, cutoff_ts: int
) -> list[Target]:
    """Targets for the history = all events before cutoff_ts, chosen from after it."""
    n_hist = sum(e.ts < cutoff_ts for e in events)
    if n_hist < max(1, policy.min_history):
        return []
    last = events[n_hist - 1]
    start = max(cutoff_ts, last.ts + policy.horizon_s)
    end = None if policy.window_s is None else cutoff_ts + policy.horizon_s + policy.window_s
    purchases = _Purchases(events)
    out: list[Target] = []
    for a in aspects:
        out.extend(_pick(events, purchases, n_hist - 1, a, start, end, policy.selection))
    return out
