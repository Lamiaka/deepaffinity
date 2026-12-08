"""Value normalisation applied identically in preprocessing and at inference time."""

from __future__ import annotations

import re

from .schema import EVENT_TYPES, Event


def normalise_value(value: object) -> str | None:
    """Lower-case, trim, collapse whitespace, strip the stray ':' Amazon puts in style keys."""
    if value is None:
        return None
    v = " ".join(str(value).strip().strip(":").split()).lower()
    return v or None


# ---------------------------------------------------------------------------------------------
# Aspect-specific canonical forms ("normalizer v2"). v1 = normalise_value only, which is what
# the first models were trained with; the version is stored in labels.json so a model bundle
# always cleans its inputs the way its training data was cleaned.

# v3 = v2 without the brand rule that stripped a leading "by" (it turned real brands such as
# Byredo or Byblos into "redo" / "blos"). Versions are frozen once data has been built with
# them: fix behaviour by adding a version, never by editing an existing one.
NORMALIZERS = ("v1", "v2", "v3")

_LETTER_SIZES = {
    "xxs": "xxs",
    "xx-small": "xxs",
    "2xs": "xxs",
    "xxsmall": "xxs",
    "xs": "xs",
    "x-small": "xs",
    "xsmall": "xs",
    "extra small": "xs",
    "extra-small": "xs",
    "s": "s",
    "small": "s",
    "m": "m",
    "medium": "m",
    "med": "m",
    "l": "l",
    "large": "l",
    "lg": "l",
    "xl": "xl",
    "x-large": "xl",
    "xlarge": "xl",
    "extra large": "xl",
    "extra-large": "xl",
    "1x-large": "xl",
    "xxl": "xxl",
    "xx-large": "xxl",
    "xxlarge": "xxl",
    "2xl": "xxl",
    "2x-large": "xxl",
    "extra extra large": "xxl",
    "xxxl": "3xl",
    "xxx-large": "3xl",
    "3xl": "3xl",
    "3x-large": "3xl",
    "xxxxl": "4xl",
    "xxxx-large": "4xl",
    "4xl": "4xl",
    "4x-large": "4xl",
    "xxxxxl": "5xl",
    "xxxxx-large": "5xl",
    "5xl": "5xl",
    "5x-large": "5xl",
}
# kept after a letter size: they are genuinely different garments ("xl tall" != "xl")
_SIZE_QUALIFIERS = {"tall", "petite", "plus", "short", "long", "regular", "big", "slim", "husky"}
_SHOE_MEDIUM = re.compile(r"(\d{1,2}(?:\.5)?)\s*(?:b\(m\)|d\(m\)|m|b|d)\s*us")
_SHOE_WIDE = re.compile(r"(\d{1,2}(?:\.5)?)\s*(?:c/d|w|e|2e|ee|3e|4e|d\(w\)|2e\(w\))\s*us")
_PARENS = re.compile(r"\s*\([^)]*\)")


def _letter_size(part: str) -> str:
    words = part.split()
    for n in (3, 2, 1):  # longest match first: "extra extra large", "extra large", "large"
        head = " ".join(words[:n])
        if len(words) >= n and head in _LETTER_SIZES:
            rest = words[n:]
            if not rest:
                return _LETTER_SIZES[head]
            if all(w in _SIZE_QUALIFIERS for w in rest):
                return " ".join([_LETTER_SIZES[head], *rest])
            if len(rest) == 1 and rest[0] in _LETTER_SIZES:  # "large xl" -> "l/xl"
                return f"{_LETTER_SIZES[head]}/{_LETTER_SIZES[rest[0]]}"
            return part
    return part


def canonical_size(v: str) -> str:
    v = _PARENS.sub("", v).strip()
    if m := _SHOE_MEDIUM.fullmatch(v):  # US shoe sizes in standard width -> the number
        return m.group(1)
    if m := _SHOE_WIDE.fullmatch(v):
        return f"{m.group(1)} wide"
    parts = [p.strip() for p in re.split(r"\s*/\s*", v) if p.strip()]
    return "/".join(_letter_size(p) for p in parts) or v


_MULTI = {
    "multi",
    "multicolor",
    "multicolored",
    "multi-color",
    "multi color",
    "multicolour",
    "multi-colored",
    "assorted",
    "assorted colors",
    "mixed",
}
# finishes and materials are not colours: "black suede" and "black patent" are black
_MATERIALS = {
    "leather",
    "suede",
    "patent",
    "nubuck",
    "canvas",
    "mesh",
    "synthetic",
    "satin",
    "nylon",
    "fabric",
    "matte",
    "gloss",
    "glossy",
    "metallic",
    "heather",
    "denim",
    "velvet",
    "wool",
    "knit",
}


def canonical_color(v: str) -> str:
    v = v.replace("gray", "grey")
    if v in _MULTI:
        return "multi"
    out = []
    for part in re.split(r"\s*/\s*", v):
        words = [w for w in part.split() if w not in _MATERIALS]
        part = " ".join(words) or part.strip()
        if part and part not in out:  # "black/black" -> "black"
            out.append(part)
    return "/".join(out) or v


def canonical_brand(v: str, strip_by: bool = False) -> str:
    v = v.replace("?", " ")
    if strip_by and v.startswith("by") and " " not in v:  # v2 only (see NORMALIZERS)
        v = re.sub(r"^by(?=[a-z]{3,})", "", v)
    v = re.sub(r"\s+(mens|womens|men's|women's|kids)$", "", v)
    v = re.sub(r"[^\w&'+ ]", " ", v)  # trailing dots, commas, stray symbols
    return " ".join(v.split()) or v


_CANONICAL = {
    "v2": {
        "size": canonical_size,
        "color": canonical_color,
        "brand": lambda v: canonical_brand(v, strip_by=True),
    },
    "v3": {"size": canonical_size, "color": canonical_color, "brand": canonical_brand},
}


def canonical_value(aspect: str | None, value: object, normalizer: str = "v1") -> str | None:
    """normalise_value, then (normalizer v2/v3) the aspect's canonical form."""
    if normalizer not in NORMALIZERS:
        raise ValueError(f"unknown normalizer {normalizer!r}; expected one of {NORMALIZERS}")
    v = normalise_value(value)
    if v is None or normalizer == "v1" or v == "<unk>":
        return v
    fn = _CANONICAL[normalizer].get(aspect or "")
    return (fn(v) or v) if fn else v


def normalise_category(category: str) -> str:
    parts = [" ".join(p.split()) for p in (category or "").split(">")]
    return " > ".join(p for p in parts if p)


def clean_event(
    event: Event,
    aspects: list[str] | None = None,
    max_text_chars: int = 200,
    normalizer: str = "v1",
) -> Event:
    """Canonical form of an event. `aspects` restricts which aspect keys are kept;
    `normalizer` selects the value canonicalisation (see canonical_value)."""
    if event.event_type not in EVENT_TYPES:
        raise ValueError(f"unknown event_type {event.event_type!r}")
    kept = {}
    for k, v in event.aspects.items():
        k = normalise_value(k)
        v = canonical_value(k, v, normalizer)
        if k and v and (aspects is None or k in aspects):
            kept[k] = v
    return Event(
        int(event.ts),
        event.event_type,
        " ".join(event.text.split())[:max_text_chars],
        normalise_category(event.category),
        kept,
    )
