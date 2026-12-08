"""MLflow setup. Everything else calls the `mlflow` API directly.

Where runs go: the MLFLOW_TRACKING_URI environment variable if set (MLflow's own convention),
otherwise `tracking.tracking_uri` from the config (default sqlite:///mlflow.db in the repo).
Tests and CI point it at a throwaway sqlite file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow


def tracking_uri(cfg) -> str | None:
    return os.environ.get("MLFLOW_TRACKING_URI") or cfg.tracking.get("tracking_uri")


def setup_mlflow(cfg) -> None:
    """Select the tracking store and the experiment named in cfg.tracking."""
    if uri := tracking_uri(cfg):
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.tracking.experiment)


def str_tags(tags: dict[str, Any]) -> dict[str, str]:
    """Drop empty values (MLflow would store the string "None")."""
    return {k: str(v) for k, v in tags.items() if v is not None}


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """Nested config -> {"train.lr": ..., ...} for mlflow.log_params."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def log_inputs(lineage: dict, context: str) -> None:
    """Fill the run's Datasets field in the MLflow UI from a lineage record.

    context "training": the training shards; "evaluation": every eval policy's examples. Each
    dataset is logged as metadata only (path + the SHA-256 preprocessing already computed), so
    nothing is re-read. (The Models field fills itself: metrics logged with model_id=...)
    """
    import warnings

    from mlflow.data.dataset_source_registry import resolve_dataset_source
    from mlflow.data.meta_dataset import MetaDataset

    data = lineage.get("data") or {}
    root = Path(data.get("root", ""))
    prefix = "/".join(root.parts[-2:])  # <data.name>/<data.version>
    files = []  # (name, path, file record)
    if context == "training" and data.get("train"):
        files.append(("train", root / "train/shards.parquet", data["train"]["files"]))
    if context == "evaluation" and data.get("eval"):
        for policy, pol in (data["eval"].get("policies") or {}).items():
            if pol:
                files.append(
                    (f"eval/{policy}", root / f"eval/{policy}/examples.parquet", pol["files"])
                )
    datasets, tags = [], []
    for name, path, recs in files:
        rec = recs.get(path.name) or {}
        if not rec.get("sha256"):
            continue
        with warnings.catch_warnings():  # MLflow registers the local source twice and warns
            warnings.simplefilter("ignore")
            source = resolve_dataset_source(str(path))
        datasets.append(
            MetaDataset(
                source=source,
                name=f"{prefix}/{name}",
                digest=rec["sha256"][:16],  # MLflow caps digests at 36 chars
            )
        )
        tags.append({"bytes": str(rec.get("bytes", "")), "sha256": rec["sha256"]})
    if datasets:
        mlflow.log_inputs(datasets=datasets, contexts=[context] * len(datasets), tags_list=tags)
