"""Category taxonomy: cut category paths back to levels that many items share.

Amazon 2018 metadata often appends a product's bullet points to its category path
("... > Dresses > Casual > Imported > Sheinside owns a warehouse in USA and EU. > ..."), so the
deepest levels identify single items. A Taxonomy keeps only the path prefixes under which at
least `min_items` distinct items (titles) were bought, and maps every category to its longest
kept prefix (the first level is always kept). Counting items rather than purchases matters: a
best-selling product's bullet points have many purchases but one item. It is learnt in
preprocessing from training users only, stored with the label space, and applied to history
and target categories alike, in preprocessing and at inference.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

SEP = " > "


def prefixes(category: str) -> list[str]:
    """'A > B > C' -> ['A', 'A > B', 'A > B > C']."""
    parts = category.split(SEP) if category else []
    return [SEP.join(parts[: i + 1]) for i in range(len(parts))]


@dataclass(frozen=True)
class Taxonomy:
    min_items: int
    paths: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def build(cls, purchases: Iterable[tuple[str, str]], min_items: int) -> Taxonomy:
        """purchases: (category, item title) of training purchases."""
        items: Counter = Counter()
        for c, _ in set(purchases):  # distinct (category, item) pairs
            for p in prefixes(c):
                items[p] += 1
        return cls(min_items, frozenset(p for p, n in items.items() if n >= min_items))

    def cut(self, category: str) -> str:
        ps = prefixes(category)
        if not ps:
            return category
        kept = ps[0]
        for p in ps[1:]:
            if p not in self.paths:
                break
            kept = p
        return kept

    def to_dict(self) -> dict:
        return {"min_items": self.min_items, "paths": sorted(self.paths)}

    @classmethod
    def from_dict(cls, d: dict) -> Taxonomy:
        return cls(int(d["min_items"]), frozenset(d["paths"]))
