"""Training preprocessing.  (da-preprocess-train)

common events (training users) -> history cut at the training limit (see split.py) ->
targets under ONE policy -> label vocabularies
(training period only) -> tokenized shards. One row per user: the whole pre-split history
with a label slot at every [CLS] (losses at all positions in one pass, paper section 3).
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import pandas as pd

from ..config import load_config
from ..features import (
    IGNORE,
    UNK,
    LabelSpace,
    Vocab,
    encode_history,
    normalise_value,
    parent_categories,
)
from ..features.encoding import tokenizer_fingerprint
from ..features.tokenizer import build_tokenizer, text_format
from .common import load_histories, load_taxonomy
from .layout import Layout
from .manifest import config_hash, guard_overwrite, read_manifest, warn, write_manifest
from .split import SplitSpec
from .targets import TargetPolicy, training_targets


def build_vocab(values, min_count: int, max_size: int, unk: bool = False) -> Vocab:
    counts = Counter(v for v in (normalise_value(x) for x in values) if v)
    kept = [v for v, c in counts.most_common(max_size) if c >= min_count and v != UNK]
    return Vocab(([UNK] if unk else []) + kept)


def build_label_space(
    train_histories, limit_ts: int, aspects: list[str], cfg, normalizer: str = "v1"
) -> LabelSpace:
    """From training users' purchases before the training limit only: values seen only by
    evaluation users or after the limit never enter the vocabulary (they map to <unk>)."""
    train_purchases = [e for ev in train_histories for e in ev if e.ts < limit_ts and e.is_purchase]
    vocabs = {
        a: build_vocab(
            (e.aspects.get(a) for e in train_purchases),
            cfg.min_label_count,
            cfg.max_labels,
            unk=True,
        )
        for a in aspects
    }
    cats = (c for e in train_purchases for c in parent_categories(e.category))
    return LabelSpace(build_vocab(cats, cfg.min_category_count, cfg.max_labels), vocabs, normalizer)


def run(cfg) -> dict:
    layout = Layout.from_cfg(cfg)
    common = read_manifest(layout.common)
    split = SplitSpec.from_cfg(cfg)
    if common["split"] != split.to_dict():
        raise ValueError("data.split differs from the one used in common preprocessing")
    normalizer = cfg.data.get("normalizer", "v1")
    if common.get("normalizer", "v1") != normalizer:
        raise ValueError(
            f"data.normalizer is {normalizer} but common events were cleaned with "
            f"{common.get('normalizer', 'v1')}. Re-run da-preprocess-common."
        )
    if common.get("category_min_items") != cfg.data.get("category_min_items"):
        raise ValueError(
            "data.category_min_items differs from the one used in common preprocessing. "
            "Re-run da-preprocess-common."
        )
    limit = split.train_limit_ts
    aspects = list(cfg.data.aspects)
    policy = TargetPolicy.from_cfg(cfg.preprocess.train_policy)
    guard_overwrite(
        layout.train,
        {
            "policy": policy.__dict__,
            "text_format": text_format(cfg.model).to_dict(),
            "labels_config": config_hash(cfg.preprocess.labels),
        },
        cfg.get("force", False),
    )
    all_histories = load_histories(layout.events)
    histories = {u: all_histories[u] for u in split.train_users(all_histories)}
    labels = build_label_space(
        histories.values(), limit, aspects, cfg.preprocess.labels, normalizer
    )
    labels.taxonomy = load_taxonomy(layout)  # travels with labels.json into every model bundle
    tok = build_tokenizer(cfg.model)
    fmt = text_format(cfg.model)

    rows, n_labels, n_unk, truncated = [], 0, 0, 0
    for uid, events in histories.items():
        hist = [e for e in events if e.ts < limit]
        targets = training_targets(events, aspects, policy, limit)
        if not targets:
            continue
        enc = encode_history(hist, tok, fmt)
        truncated += enc.first_event > 0
        K, A = enc.n_events, len(aspects)
        y = [IGNORE] * (K * A)
        cats = [0] * (K * A)
        for t in targets:
            k = t.event_index - enc.first_event
            if k < 0:
                continue  # position dropped by truncation
            a = aspects.index(t.aspect)
            vocab = labels.aspects[t.aspect]
            v = vocab.encode(t.value)  # out-of-vocabulary values become <unk>
            n_unk += v == vocab.unk_id
            y[k * A + a] = v
            cats[k * A + a] = labels.category_id(t.category)
            n_labels += 1
        if any(v != IGNORE for v in y):
            rows.append((uid, enc.input_ids, enc.cls_positions, cats, y))

    layout.train.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["user_id", "input_ids", "cls_positions", "categories", "labels"]
    ).to_parquet(layout.shards, index=False)
    labels.save(layout.labels)
    stats = {
        "users": len(rows),
        "labels": n_labels,
        "labels_unk": n_unk,
        "unk_rate": n_unk / n_labels if n_labels else 0.0,
        "train_users_total": len(histories),
        "eval_users_excluded": len(all_histories) - len(histories),
        "users_truncated": truncated,
        "label_sizes": {a: len(v) for a, v in labels.aspects.items()},
        "categories": len(labels.categories),
    }
    if not rows:
        warn("no training users with labels: check data.split, filters and label thresholds")
    write_manifest(
        layout.train,
        "train",
        {
            "aspects": aspects,
            "normalizer": normalizer,
            "split": split.to_dict(),
            "policy": policy.__dict__,
            "text_format": fmt.to_dict(),
            "tokenizer": cfg.model.get("tokenizer") or cfg.model.backbone,
            "tokenizer_fingerprint": tokenizer_fingerprint(tok),
            "common_created": common["created"],
            "config": config_hash(cfg.preprocess),
            "labels_config": config_hash(cfg.preprocess.labels),
            "stats": stats,
        },
        files=["shards.parquet", "labels.json"],
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(json.dumps(run(load_config(argv[0], argv[1:])), indent=1))


if __name__ == "__main__":
    main()
