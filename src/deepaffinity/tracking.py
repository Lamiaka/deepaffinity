"""Swappable experiment tracking. MLflow by default; `none` for tests and CI."""

from __future__ import annotations

import subprocess
from typing import Any, Protocol


class Tracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: str) -> None: ...
    def close(self) -> None: ...


class NullTracker:
    def log_params(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        pass

    def log_artifact(self, path):
        pass

    def close(self):
        pass


class MLflowTracker:
    def __init__(self, experiment: str, run_name: str | None, tracking_uri: str | None) -> None:
        import mlflow

        self.mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=run_name)
        mlflow.set_tag("git_sha", git_sha())

    def log_params(self, params):
        self.mlflow.log_params(params)

    def log_metrics(self, metrics, step=None):
        self.mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path):
        self.mlflow.log_artifact(path)

    def close(self):
        self.mlflow.end_run()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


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
