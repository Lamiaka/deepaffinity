"""Swappable experiment tracking. MLflow by default; `none` for tests and CI.

The tracking server comes from `tracking.tracking_uri` unless the MLFLOW_TRACKING_URI
environment variable is set, which wins. That keeps credentials and remote URLs (DagsHub)
out of the repo: export MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and
MLFLOW_TRACKING_PASSWORD and every command logs there instead of the local mlflow.db.
"""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Protocol


class Tracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: str, artifact_path: str | None = None) -> None: ...
    def set_tags(self, tags: dict[str, Any]) -> None: ...
    def log_dict(self, d: dict, name: str) -> None: ...
    def log_text(self, text: str, name: str) -> None: ...
    def close(self) -> None: ...

    @property
    def run_id(self) -> str | None: ...


class NullTracker:
    def log_params(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        pass

    def log_artifact(self, path, artifact_path=None):
        pass

    def set_tags(self, tags):
        pass

    def log_dict(self, d, name):
        pass

    def log_text(self, text, name):
        pass

    def close(self):
        pass

    run_id = None
    tracking_uri = None


class MLflowTracker:
    def __init__(self, experiment: str, run_name: str | None, tracking_uri: str | None) -> None:
        import mlflow

        self.mlflow = mlflow
        self.tracking_uri = resolve_tracking_uri(tracking_uri)
        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(experiment)
        self._run = mlflow.start_run(run_name=run_name)
        mlflow.set_tag("git_sha", git_sha())

    @property
    def run_id(self) -> str:
        return self._run.info.run_id

    def log_params(self, params):
        self.mlflow.log_params(params)

    def log_metrics(self, metrics, step=None):
        self.mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path, artifact_path=None):
        self.mlflow.log_artifact(path, artifact_path)

    def set_tags(self, tags):
        # MLflow tag values are strings of at most 8000 characters
        self.mlflow.set_tags({k: str(v)[:8000] for k, v in tags.items() if v is not None})

    def log_dict(self, d, name):
        self.mlflow.log_text(json.dumps(d, indent=1, default=str), name)

    def log_text(self, text, name):
        self.mlflow.log_text(text, name)

    def close(self):
        self.mlflow.end_run()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def resolve_tracking_uri(configured: str | None) -> str | None:
    """MLFLOW_TRACKING_URI (e.g. https://dagshub.com/<user>/<repo>.mlflow) beats the config."""
    return os.environ.get("MLFLOW_TRACKING_URI") or configured


def make_tracker(cfg) -> Tracker:
    backend = cfg.get("backend", "mlflow")
    if backend == "none":
        return NullTracker()
    if backend == "mlflow":
        return MLflowTracker(cfg.experiment, cfg.get("run_name"), cfg.get("tracking_uri"))
    raise ValueError(f"unknown tracking backend: {backend}")


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out
