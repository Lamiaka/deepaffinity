"""Label vocabularies: lookup and decoding (shared). Building them is preprocessing's job."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import canonical_value
from .taxonomy import Taxonomy

IGNORE = -100


UNK = "<unk>"


@dataclass
class Vocab:
    """Value vocabulary. Aspect vocabularies start with UNK ("<unk>"): any value that is
    known to exist but is not in the vocabulary (rare, or unseen in training) maps to it,
    so the model learns an explicit "none of the values I know" class. Category
    vocabularies have no UNK entry (the model shifts them; 0 means unknown category)."""

    values: list[str] = field(default_factory=list)
    aspect: str | None = None  # which aspect's canonical form to apply (None: generic only)
    normalizer: str = "v1"

    def _norm(self, value) -> str | None:
        return canonical_value(self.aspect, value, self.normalizer)

    def __post_init__(self) -> None:
        self._index = {v: i for i, v in enumerate(self.values)}
        self.unk_id = self._index.get(UNK)

    def __len__(self) -> int:
        return len(self.values)

    def __contains__(self, value: str) -> bool:
        """True for real (non-UNK) vocabulary values."""
        v = self._norm(value)
        return v is not None and v != UNK and v in self._index

    def encode(self, value: str | None) -> int:
        """None -> IGNORE (no label). Out-of-vocabulary -> UNK id if the vocab has one."""
        v = self._norm(value)
        if v is None:
            return IGNORE
        idx = self._index.get(v)
        if idx is not None:
            return idx
        return IGNORE if self.unk_id is None else self.unk_id

    def decode(self, idx: int) -> str:
        return self.values[idx]

    def canonical(self, value: str | None) -> str | None:
        """The vocabulary form of a value: itself if known, UNK if not, None if missing."""
        i = self.encode(value)
        return None if i == IGNORE else self.values[i]


@dataclass
class LabelSpace:
    """Category vocabulary (model context) + one value vocabulary per aspect.

    Category ids given to the model are shifted by one: 0 means unknown category.
    """

    categories: Vocab
    aspects: dict[str, Vocab]
    normalizer: str = "v1"  # value canonicalisation the vocabularies were built with
    taxonomy: Taxonomy | None = None  # category cleaning (data.category_min_items), if any

    def __post_init__(self) -> None:
        for a, v in self.aspects.items():
            v.aspect, v.normalizer = a, self.normalizer

    @property
    def aspect_names(self) -> list[str]:
        return list(self.aspects)

    def cut_category(self, category: str) -> str:
        """The category as the model saw it in training (taxonomy applied, if any)."""
        return self.taxonomy.cut(category) if self.taxonomy else category

    def category_id(self, category: str) -> int:
        """Most specific known ancestor, so unseen leaf categories still get context."""
        from .schema import parent_categories

        for c in parent_categories(category):
            i = self.categories.encode(c)
            if i != IGNORE:
                return i + 1
        return 0

    def save(self, path: str | Path) -> None:
        data = {
            "normalizer": self.normalizer,
            "categories": self.categories.values,
            "aspects": {k: v.values for k, v in self.aspects.items()},
        }
        if self.taxonomy is not None:  # absent = no cleaning, so older label spaces are unchanged
            data["taxonomy"] = self.taxonomy.to_dict()
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> LabelSpace:
        data = json.loads(Path(path).read_text())
        return cls(
            Vocab(data["categories"]),
            {k: Vocab(v) for k, v in data["aspects"].items()},
            data.get("normalizer", "v1"),  # bundles from before normalizer v2 existed
            Taxonomy.from_dict(data["taxonomy"]) if "taxonomy" in data else None,
        )
