"""Convert Amazon review dumps into the raw event table (cleaning happens in common.py).

Reviews stand in for purchases (review time ~ purchase time). There are no search queries.

* Amazon Reviews 2018 (Ni et al.): per-review `style` holds the purchased variant,
  e.g. {"Size:": " Large", "Color:": " Black"}; brand and category come from metadata.
* Amazon Reviews 2023 (Hou et al.): item `details` hold Brand, Color, Size, Style, Theme...;
  `store` is a brand fallback.
Download the category files yourself (see data/README.md) and point the config at them.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from .item_features import extract_aspects, split_category


def read_jsonl(path: str | Path) -> Iterator[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _clean(v) -> str | None:
    if v is None:
        return None
    v = str(v).strip().strip(":").strip()
    return v or None


def _category(cats) -> str:
    return " > ".join(c.strip() for c in (cats or []) if c and c.strip())


def _merge_aspects(dicts: list[dict[str, str]]) -> tuple[dict[str, str], int]:
    """Keep a value only if every copy that has the aspect agrees (case-insensitive).
    Returns (aspects, number of aspects dropped because copies conflicted)."""
    merged, dropped = {}, 0
    for k in {k for d in dicts for k in d}:
        values = {d[k].lower() for d in dicts if d.get(k)}
        if len(values) == 1:
            merged[k] = next(d[k] for d in dicts if d.get(k))
        else:
            dropped += 1
    return merged, dropped


def load_2018(
    reviews_path: str,
    meta_path: str,
    aspect_map: dict[str, str],
    item_features: bool = False,
    max_description_chars: int = 100,
) -> pd.DataFrame:
    """aspect_map maps style keys to aspect names, e.g. {"Size:": "size", "Color:": "color"}.

    item_features: drop the `feature` bullets that the dumps copy into `category`, and turn
    them into context aspects (material, sole, closure, care, origin, description); see
    item_features.py. Off = categories and aspects exactly as before.

    The 2018 dumps copy one review across the variants of an article (same reviewer, time and
    text, different size/colour). Such copies are collapsed into ONE purchase of that article;
    an aspect is kept only when all copies agree, since the variant actually bought is unknown.
    Collapse statistics are attached as df.attrs["source_stats"].
    """
    meta = {}
    for m in read_jsonl(meta_path):
        cats, extra = m.get("category"), {}
        if item_features:
            cats = split_category(cats, m.get("feature"))
            extra = extract_aspects(m.get("feature"), m.get("description"), max_description_chars)
        meta[m["asin"]] = (m.get("title", ""), _clean(m.get("brand")), _category(cats), extra)
    groups: dict[tuple, list] = {}
    n_reviews = n_no_meta = 0
    for r in read_jsonl(reviews_path):
        n_reviews += 1
        item = meta.get(r.get("asin"))
        if not item or "unixReviewTime" not in r:
            n_no_meta += 1
            continue
        title, brand, cat, extra = item
        aspects = dict(extra)  # context aspects; the purchase's own style/brand win
        for k, name in aspect_map.items():
            v = _clean((r.get("style") or {}).get(k))
            if v:
                aspects[name] = v
        if brand:
            aspects["brand"] = brand
        # same person, same moment, same review of the same article (title) = one purchase
        key = (
            r["reviewerID"],
            int(r["unixReviewTime"]),
            r.get("reviewText", ""),
            r.get("summary", ""),
            title,
        )
        groups.setdefault(key, []).append((cat, aspects))
    rows, n_conflicts, n_collapsed = [], 0, 0
    for (user, ts, _, _, title), copies in groups.items():
        merged, dropped = _merge_aspects([a for _, a in copies])
        n_conflicts += dropped
        n_collapsed += len(copies) - 1
        rows.append((user, ts, "purchase", title[:200], copies[0][0], json.dumps(merged)))
    df = pd.DataFrame(rows, columns=["user_id", "ts", "event_type", "text", "category", "aspects"])
    df.attrs["source_stats"] = {
        "reviews_read": n_reviews,
        "reviews_without_metadata": n_no_meta,
        "variant_copies_collapsed": n_collapsed,
        "aspects_dropped_conflicting_copies": n_conflicts,
        "purchases": len(df),
    }
    return df


def load_2023(reviews_path: str, meta_path: str, aspect_map: dict[str, str]) -> pd.DataFrame:
    """aspect_map maps `details` keys to aspect names, e.g. {"Brand": "brand", "Color": "color"}."""
    meta = {}
    for m in read_jsonl(meta_path):
        details = m.get("details") or {}
        aspects = {name: _clean(details.get(k)) for k, name in aspect_map.items()}
        if not aspects.get("brand") and _clean(m.get("store")):
            aspects["brand"] = _clean(m.get("store"))
        meta[m["parent_asin"]] = (
            m.get("title", ""),
            _category(m.get("categories")),
            {k: v for k, v in aspects.items() if v},
        )
    rows = []
    for r in read_jsonl(reviews_path):
        item = meta.get(r.get("parent_asin"))
        if not item:
            continue
        title, cat, aspects = item
        rows.append(
            (
                r["user_id"],
                int(r["timestamp"]) // 1000,
                "purchase",
                title[:200],
                cat,
                json.dumps(aspects),
            )
        )
    return pd.DataFrame(
        rows, columns=["user_id", "ts", "event_type", "text", "category", "aspects"]
    )
