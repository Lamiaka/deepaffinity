"""Batch Affinity Embeddings for every user.  (da-embed configs/x.yaml checkpoint=<bundle>)

Reads infer/histories.parquet from da-preprocess-infer, writes infer/embeddings.parquet.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from ..config import load_config
from ..device import pick_device
from ..features import events_from_records
from ..preprocess.layout import Layout
from .predictor import Predictor


def run(cfg) -> str:
    layout = Layout.from_cfg(cfg)
    pred = Predictor.from_bundle(cfg.checkpoint, pick_device(cfg.train.device))
    df = pd.read_parquet(layout.infer / "histories.parquet")
    rows = []
    for r in df.itertuples(index=False):
        emb = pred.affinity_embedding(events_from_records(json.loads(r.events)))
        rows.append((r.user_id, r.cutoff_ts, emb.float().cpu().numpy().tolist()))
    out = layout.infer / "embeddings.parquet"
    pd.DataFrame(rows, columns=["user_id", "cutoff_ts", "embedding"]).to_parquet(out, index=False)
    return str(out)


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(run(load_config(argv[0], argv[1:])))


if __name__ == "__main__":
    main()
