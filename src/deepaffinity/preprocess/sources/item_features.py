"""Item attributes from Amazon 2018 metadata bullets (`feature`), and categories without them.

The 2018 dumps often append an item's `feature` bullets to its `category` list
("... > Wrist Watches > Round watch with contrasting navy bezel > Quartz movement > ..."), which
turns the category into an item identifier. `split_category` drops those copies, leaving the
browse path ("... > Men > Watches > Wrist Watches"). `extract_aspects` turns the bullets into
named context aspects (shown on history events only, never predicted):

    material   "60% Cotton/40% Polyester" -> "cotton/polyester" (fibres >= 15%, largest first)
    sole       "Rubber sole"              -> "rubber"
    closure    "Lace-up closure"          -> "lace-up"
    care       "Machine Wash Cold"        -> "machine wash"
    origin     "Imported" / "Made in USA" -> "imported" / "made in usa"
    description  the remaining free-text bullets (or the first `description` entry), joined
                 with "; " and cut to `max_description_chars`

Rule-based on purpose: transparent, deterministic, and the same at inference.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

CONTEXT_ASPECTS = ("material", "sole", "closure", "care", "origin", "description")

_PCT = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*%\s*([A-Za-z][A-Za-z \-]*?)(?=\s*(?:[,/;&+]|\band\b|\d|$))"
)
_PCT_AFTER = re.compile(r"([A-Za-z][A-Za-z \-]*?)\s+(\d{1,3}(?:\.\d+)?)\s*%")
_CARE = [
    ("machine wash", re.compile(r"(?i)machine[\s-]*wash")),
    ("hand wash", re.compile(r"(?i)hand[\s-]*wash")),
    ("dry clean", re.compile(r"(?i)dry[\s-]*clean")),
    ("wipe clean", re.compile(r"(?i)wipe|spot[\s-]*clean")),
]
_ORIGIN = re.compile(r"(?i)^\s*(imported|made in (?:the )?([a-z .]+?))\s*\.?\s*$")
_BEFORE = {
    "sole": re.compile(r"(?i)^\s*([a-z][a-z \-]{0,30}?)\s+sole\b"),
    "closure": re.compile(r"(?i)^\s*([a-z][a-z \-]{0,30}?)\s+closure\b"),
}
_STOP = {"and", "with", "a", "the", "of"}
# "100% UV protection", "100% satisfaction guarantee" are not materials
_NOT_MATERIAL = re.compile(
    r"(?i)uv|parts|labor|satisfaction|guarantee|warranty|refund|money|brand new|authentic|"
    r"quality|customer|polarized|protection"
)
# a short bullet that only names a material ("Polyester", "Cotton blend", "Leather")
_FIBRES = re.compile(
    r"(?i)^(?:100\s*%\s*)?((?:faux |genuine |full[- ]grain |vegan |sterling )?"
    r"(?:cotton|polyester|leather|synthetic|nylon|suede|acrylic|wool|merino wool|silk|rayon|"
    r"spandex|elastane|linen|viscose|canvas|denim|fleece|cashmere|modal|mesh|textile|man[- ]?made|"
    r"silver|gold|stainless steel|alloy|titanium|plastic|resin)(?: blend)?)\s*\.?$"
)


def _words(s: str) -> str:
    return " ".join(w for w in re.sub(r"[^a-z \-]", " ", s.lower()).split() if w not in _STOP)


def material(bullet: str) -> str | None:
    if _NOT_MATERIAL.search(bullet):
        return None
    only = _FIBRES.match(bullet.strip())
    if only:
        return _words(only.group(1))
    pairs = [(float(p), _words(f)) for p, f in _PCT.findall(bullet)]
    if not pairs:
        pairs = [(float(p), _words(f)) for f, p in _PCT_AFTER.findall(bullet)]
    fibres = [(p, f) for p, f in pairs if f and p >= 15]
    if not fibres:
        return None
    seen, out = set(), []
    for _, f in sorted(fibres, key=lambda x: -x[0]):
        if f not in seen:
            seen.add(f)
            out.append(f)
    return "/".join(out)


def _one(bullet: str) -> tuple[str, str] | None:
    """(aspect, value) if the bullet is a structured attribute, else None."""
    m = material(bullet)
    if m:
        return "material", m
    for name, rx in _BEFORE.items():
        hit = rx.search(bullet)
        if hit and _words(hit.group(1)):
            return name, _words(hit.group(1))
    for value, rx in _CARE:
        if rx.search(bullet) and len(bullet) < 60:
            return "care", value
    hit = _ORIGIN.match(bullet)
    if hit:
        return "origin", "imported" if hit.group(1).lower() == "imported" else _words(hit.group(1))
    return None


def extract_aspects(
    features: Sequence[str] | None,
    description: Sequence[str] | str | None = None,
    max_description_chars: int = 100,
) -> dict[str, str]:
    out: dict[str, str] = {}
    free: list[str] = []
    for b in features or []:
        b = " ".join(str(b).split())
        if not b:
            continue
        hit = _one(b)
        if hit and hit[0] not in out:
            out[hit[0]] = hit[1]
        elif not hit:
            free.append(b)
    if not free and description:
        first = description if isinstance(description, str) else next(iter(description), "")
        first = " ".join(str(first).split())
        if first:
            free.append(first)
    if free:
        out["description"] = "; ".join(free)[:max_description_chars].strip()
    return out


def split_category(category: Sequence[str] | None, features: Sequence[str] | None) -> list[str]:
    """Category levels minus those copied from the item's feature bullets (exact match, after
    whitespace normalisation). Levels after the first copied one are dropped too: the browse
    path always comes first, and what follows a copied bullet is item text."""
    copied = {" ".join(str(f).split()) for f in features or []}
    out = []
    for c in category or []:
        c = " ".join(str(c).split())
        if not c:
            continue
        if c in copied:
            break
        out.append(c)
    return out
