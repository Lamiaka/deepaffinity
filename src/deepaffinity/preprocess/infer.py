"""Batch inference preprocessing.  (da-preprocess-infer)

Shared steps only: histories cut at a cutoff, no targets, no labels. Reads the common event
table by default, or any raw file that went through common.clean_frame. The online
Predictor does the same per request (features.clean_event + encode_history).
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from ..config import load_config
from ..features import Event
from .common import load_histories
from .layout import Layout
from .manifest import write_manifest


def cut_histories(
    histories: dict[str, list[Event]], cutoff_ts: int | None
) -> dict[str, list[Event]]:
    if cutoff_ts is None:
        return {u: list(ev) for u, ev in histories.items() if ev}
    return {u: h for u, ev in histories.items() if (h := [e for e in ev if e.ts < cutoff_ts])}


def run(cfg) -> dict:
    layout = Layout.from_cfg(cfg)
    cutoff = cfg.preprocess.get("infer_cutoff_ts")
    cutoff = None if cutoff is None else int(cutoff)
    histories = cut_histories(load_histories(layout.events), cutoff)
    rows = [(u, cutoff, json.dumps([e.to_record() for e in h])) for u, h in histories.items()]
    layout.infer.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["user_id", "cutoff_ts", "events"]).to_parquet(
        layout.infer / "histories.parquet", index=False
    )
    stats = {"users": len(rows)}
    write_manifest(
        layout.infer, "infer", {"cutoff_ts": cutoff, "stats": stats}, files=["histories.parquet"]
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(json.dumps(run(load_config(argv[0], argv[1:])), indent=1))


if __name__ == "__main__":
    main()
