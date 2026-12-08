"""MLflow Model Registry: one registered model per dataset, one version per training run.

    deepaffinity-<data.name>   version N  <- training run (code / config / data lineage in its tags)
                               alias "champion"   the model that serves / gets published
                               alias "challenger" the latest candidate that lost the gate

Each version is a full MLflow pyfunc model (serving/pyfunc.py: bundle + weights + code), so
`models:/deepaffinity-<data.name>@champion` loads and serves with plain MLflow. Version tags only
add what the run cannot know: gate.* (da-gate) and hf_repo / hf_revision (da-publish).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .lineage import read_bundle_lineage
from .tracking import setup_mlflow


def enabled(cfg) -> bool:
    return bool(cfg.get("registry", {}).get("enabled", False))


def registry_name(cfg) -> str:
    return cfg.get("registry", {}).get("name") or f"deepaffinity-{cfg.data.name}"


def client(cfg) -> MlflowClient:
    setup_mlflow(cfg)
    return MlflowClient()


def rel_path(path: str | Path) -> str:
    """Repo-relative when possible, so no personal absolute paths end up in the registry."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def register_bundle(cfg, bundle: str | Path) -> dict:
    """Inside the active training run: log the bundle as an MLflow model and register it as a
    new version. Returns {"name", "version"}, also written into the bundle's lineage.json."""
    from .serving.pyfunc import log_model

    bundle = Path(bundle)
    mi = log_model(bundle, registered_model_name=registry_name(cfg))
    info = {"name": registry_name(cfg), "version": str(mi.registered_model_version)}
    mlflow.set_tags({"registry.name": info["name"], "registry.version": info["version"]})
    lineage = read_bundle_lineage(bundle)
    lineage["registry"] = info
    (bundle / "lineage.json").write_text(json.dumps(lineage, indent=1, default=str))
    return info


def version_by_alias(cfg, alias: str):
    try:
        return client(cfg).get_model_version_by_alias(registry_name(cfg), alias)
    except MlflowException:
        return None


def set_alias(cfg, info: dict[str, Any], alias: str) -> None:
    """Point `alias` (champion / challenger) at this version; MLflow moves it off the old one."""
    client(cfg).set_registered_model_alias(info["name"], alias, info["version"])


def bundle_for_version(mv) -> str:
    """Local folder of a registry version's bundle (inside its MLflow model), for evaluation."""
    uri = f"models:/{mv.name}/{mv.version}"
    location = mlflow.get_logged_model(mv.source.split("/")[-1]).artifact_location
    if location.startswith("file://") or "://" not in location:  # local store: no copy
        root = Path(location.removeprefix("file://"))
    else:
        root = Path(mlflow.artifacts.download_artifacts(uri))
    flavor = mlflow.models.Model.load(root).flavors["python_function"]
    return str(root / flavor["artifacts"]["bundle"]["path"])


def model_id(cfg, info: dict[str, Any] | None) -> str | None:
    """MLflow logged-model id ("m-...") of a registry version {name, version}, if any."""
    if not info:
        return None
    try:
        mv = client(cfg).get_model_version(info["name"], info["version"])
    except MlflowException:
        return None
    src = mv.source or ""
    return src.split("/")[-1] if src.startswith("models:/") else None


def set_version_tags(cfg, info: dict[str, Any], tags: dict[str, Any]) -> None:
    c = client(cfg)
    for k, v in tags.items():
        c.set_model_version_tag(info["name"], info["version"], k, str(v))
