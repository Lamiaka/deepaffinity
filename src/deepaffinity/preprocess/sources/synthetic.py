"""Synthetic shoppers with stable, slowly drifting preferences. Used by tests and CI so the
whole pipeline runs without downloading anything."""

from __future__ import annotations

import json
import random

import pandas as pd

CATS = [
    "Clothing > Women > Dresses",
    "Clothing > Women > Tops",
    "Clothing > Men > Shirts",
    "Shoes > Women > Sneakers",
    "Shoes > Men > Boots",
]
BRANDS = ["acme", "zephyr", "northwind", "lumen", "orbit", "solace"]
SIZES = ["xs", "s", "m", "l", "xl"]
COLORS = ["black", "white", "navy", "red", "green", "beige"]


def make_events(
    n_users: int = 200,
    events_per_user: tuple[int, int] = (6, 20),
    start_ts: int = 1_600_000_000,
    days: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for u in range(n_users):
        brand = rng.choice(BRANDS)
        size_i = rng.randrange(len(SIZES))
        colors = rng.sample(COLORS, 2)
        n = rng.randint(*events_per_user)
        times = sorted(start_ts + rng.randrange(days * 86400) for _ in range(n))
        for t in times:
            if rng.random() < 0.05:  # slow drift
                size_i = min(len(SIZES) - 1, max(0, size_i + rng.choice([-1, 1])))
            cat = rng.choice(CATS)
            aspects = {
                "brand": brand if rng.random() < 0.7 else rng.choice(BRANDS),
                "size": SIZES[size_i] if rng.random() < 0.8 else rng.choice(SIZES),
                "color": rng.choice(colors) if rng.random() < 0.7 else rng.choice(COLORS),
            }
            title = f"{aspects['brand']} {cat.split(' > ')[-1].lower()[:-1]} {aspects['color']}"
            rows.append((f"u{u}", t, "purchase", title, cat, json.dumps(aspects)))
    return pd.DataFrame(
        rows, columns=["user_id", "ts", "event_type", "text", "category", "aspects"]
    )
