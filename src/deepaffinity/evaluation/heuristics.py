"""Heuristic baselines from the paper (after Eshel et al., 2021).

MCV  - most common value per category, backing off to parent categories.
PMCV - the user's own most common value for the aspect (in the target category tree),
       falling back to MCV.
MRV  - the user's most recent value, falling back to MCV.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

from ..features import Event, parent_categories
from ..features import normalise_value as normalise


class MCV:
    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.global_counts: dict[str, Counter] = defaultdict(Counter)

    def fit(self, histories: Iterable[Sequence[Event]], aspects: Sequence[str]) -> MCV:
        for events in histories:
            for e in events:
                if not e.is_purchase:
                    continue
                for a in aspects:
                    v = e.aspects.get(a)
                    if not v:
                        continue
                    v = normalise(v)
                    for c in parent_categories(e.category):
                        self.counts[(a, c)][v] += 1
                    self.global_counts[a][v] += 1
        return self

    def predict(self, aspect: str, category: str) -> str | None:
        for c in parent_categories(category):
            cnt = self.counts.get((aspect, c))
            if cnt:
                return cnt.most_common(1)[0][0]
        cnt = self.global_counts.get(aspect)
        return cnt.most_common(1)[0][0] if cnt else None


def _user_values(history: Sequence[Event], aspect: str, category: str) -> list[str]:
    """User's past values for the aspect, preferring the most specific shared category."""
    for c in parent_categories(category):
        vals = [
            normalise(e.aspects[aspect])
            for e in history
            if e.is_purchase and e.aspects.get(aspect) and c in parent_categories(e.category)
        ]
        if vals:
            return vals
    return [
        normalise(e.aspects[aspect]) for e in history if e.is_purchase and e.aspects.get(aspect)
    ]


class PMCV:
    def __init__(self, mcv: MCV) -> None:
        self.mcv = mcv

    def predict(self, history: Sequence[Event], aspect: str, category: str) -> str | None:
        vals = _user_values(history, aspect, category)
        if vals:
            return Counter(vals).most_common(1)[0][0]
        return self.mcv.predict(aspect, category)


class MRV:
    def __init__(self, mcv: MCV) -> None:
        self.mcv = mcv

    def predict(self, history: Sequence[Event], aspect: str, category: str) -> str | None:
        vals = _user_values(history, aspect, category)
        return vals[-1] if vals else self.mcv.predict(aspect, category)
