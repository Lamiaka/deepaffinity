"""Batch Affinity Embeddings for every user.  (da-embed configs/x.yaml checkpoint=<bundle>)

Reads the cleaned event table (common/events.parquet) directly, cuts each history at
embed.cutoff_ts (null = full history), and writes one embedding per user to
embed.output_dir/embeddings.parquet, with a manifest naming the model and the data.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ..config import load_config
from ..device import pick_device
from ..preprocess.common import load_histories
from ..preprocess.layout import Layout
from .predictor import Predictor


def run(cfg) -> str:
    from ..evaluation.evaluate import checkpoint_identity

    layout = Layout.from_cfg(cfg)
    ecfg = cfg.get("embed", {})
    cutoff = ecfg.get("cutoff_ts")
    histories = load_histories(layout.events)
    if cutoff is not None:
        histories = {u: [e for e in h if e.ts < int(cutoff)] for u, h in histories.items()}
    users = [u for u, h in histories.items() if h]
    pred = Predictor.from_bundle(cfg.checkpoint, pick_device(cfg.train.device))
    batch = int(ecfg.get("batch_size", cfg.get("eval", {}).get("batch_size", 32)))
    rows, chunk = [], batch * 20
    for s in tqdm(range(0, len(users), chunk), desc="embed users", unit="chunk"):
        part = users[s : s + chunk]
        embs = pred.affinity_embeddings([histories[u] for u in part], batch_size=batch)
        rows += [(u, e.float().cpu().tolist()) for u, e in zip(part, embs, strict=True)]
    out_dir = Path(ecfg.get("output_dir") or f"outputs/embed/{cfg.run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "embeddings.parquet"
    pd.DataFrame(rows, columns=["user_id", "embedding"]).assign(cutoff_ts=cutoff).to_parquet(
        out, index=False
    )
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "users": len(rows),
        "cutoff_ts": cutoff,
        "data": str(layout.root),
        "checkpoint": checkpoint_identity(cfg.checkpoint),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return str(out)


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(run(load_config(argv[0], argv[1:])))


if __name__ == "__main__":
    main()
