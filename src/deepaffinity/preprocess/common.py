"""Shared preprocessing steps: load raw -> clean -> filter users.  (da-preprocess-common)

Output: common/events.parquet (one row per cleaned event) + manifest. Every later stage,
training, evaluation and batch inference, starts from this table, and the online Predictor
applies the same `clean_event` to incoming requests.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..features import Event, Taxonomy, clean_event
from .layout import Layout
from .manifest import config_hash, guard_overwrite, warn, write_manifest
from .sources import amazon, synthetic
from .split import TEMPORAL, SplitSpec

COLUMNS = ["user_id", "ts", "event_type", "text", "category", "aspects"]


def load_raw(cfg) -> pd.DataFrame:
    src = cfg.data.source
    if src == "synthetic":
        return synthetic.make_events(**cfg.data.get("synthetic", {}))
    if src == "amazon2018":
        return amazon.load_2018(
            cfg.data.reviews_path,
            cfg.data.meta_path,
            dict(cfg.data.aspect_map),
            item_features=bool(cfg.data.get("item_features", False)),
            max_description_chars=int(cfg.data.get("max_description_chars", 100)),
        )
    if src == "amazon2023":
        return amazon.load_2023(
            cfg.data.reviews_path, cfg.data.meta_path, dict(cfg.data.aspect_map)
        )
    raise ValueError(f"unknown data source {src}")


def clean_frame(df: pd.DataFrame, aspects: list[str], normalizer: str = "v1") -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        aspects_d = json.loads(r.aspects) if isinstance(r.aspects, str) else (r.aspects or {})
        e = clean_event(
            Event(int(r.ts), r.event_type, r.text or "", r.category or "", aspects_d),
            aspects,
            normalizer=normalizer,
        )
        rows.append(
            (
                str(r.user_id),
                e.ts,
                e.event_type,
                e.text,
                e.category,
                json.dumps(e.aspects, sort_keys=True),
            )
        )
    out = pd.DataFrame(rows, columns=COLUMNS)
    # Amazon dumps contain repeated reviews; identical events would leak into targets
    out = out.drop_duplicates()
    return out.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)


def filter_users(
    df: pd.DataFrame, min_purchases: int, drop_top_frac: float, count_before_ts: int | None = None
) -> pd.DataFrame:
    """Paper: drop users with < min_purchases purchases and the top drop_top_frac most active.
    Counting only events before `count_before_ts` keeps test-period activity from deciding
    who is in the dataset."""
    scope = df if count_before_ts is None else df[df.ts < count_before_ts]
    purchases = scope[scope.event_type == "purchase"].groupby("user_id").size()
    keep = set(purchases[purchases >= min_purchases].index)
    if drop_top_frac > 0 and len(scope):
        activity = scope.groupby("user_id").size()
        keep &= set(activity[activity <= activity.quantile(1 - drop_top_frac)].index)
    return df[df.user_id.isin(keep)]


def sample_users(df: pd.DataFrame, max_users: int | None, seed: int) -> pd.DataFrame:
    users = df.user_id.drop_duplicates()
    if not max_users or len(users) <= max_users:
        return df
    return df[df.user_id.isin(set(users.sample(max_users, random_state=seed)))]


def apply_taxonomy(
    df: pd.DataFrame, split: SplitSpec, min_items: int, path: Path
) -> tuple[pd.DataFrame, dict]:
    """Learn the category taxonomy from training users' purchases before the training limit,
    cut every event's category with it (history and targets alike), save it to `path`."""
    users = set(split.train_users(df.user_id.unique()))
    train = df[df.user_id.isin(users) & (df.ts < split.train_limit_ts)]
    bought = train[train.event_type == "purchase"]
    tax = Taxonomy.build(zip(bought.category, bought.text, strict=True), min_items)
    before = df.category.nunique()
    cut = {c: tax.cut(c) for c in df.category.unique()}
    df = df.assign(category=df.category.map(cut))
    path.write_text(json.dumps(tax.to_dict(), indent=1))
    changed = sum(a != b for a, b in cut.items())
    return df, {
        "min_items": min_items,
        "kept_paths": len(tax.paths),
        "categories_before": int(before),
        "categories_after": int(df.category.nunique()),
        "categories_cut": int(changed),
    }


def load_taxonomy(layout: Layout) -> Taxonomy | None:
    return (
        Taxonomy.from_dict(json.loads(layout.taxonomy.read_text()))
        if layout.taxonomy.exists()
        else None
    )


def run(cfg) -> dict:
    layout = Layout.from_cfg(cfg)
    guard_overwrite(layout.common, {"data_config": config_hash(cfg.data)}, cfg.get("force", False))
    aspects = list(cfg.data.aspects)  # target aspects (predicted)
    context = [a for a in cfg.data.get("context_aspects") or [] if a not in aspects]
    split = SplitSpec.from_cfg(cfg)
    raw = load_raw(cfg)
    source_stats = dict(raw.attrs.get("source_stats", {}))
    normalizer = cfg.data.get("normalizer", "v1")
    df = clean_frame(raw, aspects + context, normalizer)
    df = filter_users(
        df,
        cfg.data.min_purchases,
        cfg.data.drop_top_frac,
        split.train_limit_ts if cfg.data.get("filter_on_train_only") else None,
    )
    df = sample_users(df, cfg.data.get("max_users"), cfg.seed)
    layout.common.mkdir(parents=True, exist_ok=True)
    min_items = cfg.data.get("category_min_items")
    files = ["events.parquet"]
    taxonomy_stats = None
    if min_items:
        df, taxonomy_stats = apply_taxonomy(df, split, int(min_items), layout.taxonomy)
        files.append(layout.taxonomy.name)
    df.to_parquet(layout.events, index=False)
    parsed = df.aspects.map(json.loads)
    stats = {
        "source": source_stats,
        "users": int(df.user_id.nunique()),
        "events": len(df),
        "events_before_train_limit": int((df.ts < split.train_limit_ts).sum()),
        "ts_min": int(df.ts.min()) if len(df) else None,
        "ts_max": int(df.ts.max()) if len(df) else None,
        "aspect_coverage": {
            a: float(parsed.map(lambda d, a=a: a in d).mean()) for a in aspects + context
        },
        "taxonomy": taxonomy_stats,
    }
    warnings = []
    if stats["users"] == 0:
        warnings.append("no users left after filtering")
    elif split.mode == TEMPORAL and stats["events_before_train_limit"] == stats["events"]:
        warnings.append(
            "no events on or after data.split_ts: evaluation sets will be empty. "
            "Move the split earlier (data ends at ts_max in this manifest)."
        )
    for w in warnings:
        warn(w)
    stats["warnings"] = warnings
    write_manifest(
        layout.common,
        "common",
        {
            "data_config": config_hash(cfg.data),
            "aspects": aspects,
            "context_aspects": context or None,
            "normalizer": normalizer,
            "category_min_items": min_items,
            "split": split.to_dict(),
            "stats": stats,
        },
        files=files,
    )
    return stats


def load_histories(path: str | Path, users: set[str] | None = None) -> dict[str, list[Event]]:
    df = pd.read_parquet(path)
    if users is not None:
        df = df[df.user_id.isin(users)]
    out: dict[str, list[Event]] = defaultdict(list)
    for r in df.sort_values(["user_id", "ts"], kind="stable").itertuples(index=False):
        out[r.user_id].append(
            Event(int(r.ts), r.event_type, r.text, r.category, json.loads(r.aspects))
        )
    return dict(out)


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(json.dumps(run(load_config(argv[0], argv[1:])), indent=1))


if __name__ == "__main__":
    main()
