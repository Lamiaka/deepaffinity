"""MLflow setup. Everything else calls the `mlflow` API directly.

Where runs go: the MLFLOW_TRACKING_URI environment variable if set (MLflow's own convention),
otherwise `tracking.tracking_uri` from the config (default sqlite:///mlflow.db in the repo).
Tests and CI point it at a throwaway sqlite file.
"""

from __future__ import annotations

import os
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
