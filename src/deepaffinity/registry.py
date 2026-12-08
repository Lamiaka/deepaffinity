"""MLflow Model Registry: one registered model per dataset, one version per training run.

    deepaffinity-<data.name>   version N  <- training run, tags = lineage summary
                               alias "champion"   the model that serves / gets published
                               alias "challenger" the latest candidate that lost the gate

What is logged with the run is the bundle *metadata* (bundle.json, labels.json, lineage.json,
config.yaml, heads.pt): small, and enough to audit a version. The backbone weights (~500 MB)
stay in checkpoints/ and on the Hugging Face Hub, so a version records where they live, in tags:
    local_path   repo-relative checkpoint folder on the machine that trained it
    hf_repo      Hub repo id, and hf_revision the commit, once published (da-publish)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .lineage import read_bundle_lineage
from .tracking import resolve_tracking_uri

META_FILES = ["bundle.json", "labels.json", "lineage.json", "config.yaml", "heads.pt"]


def enabled(cfg) -> bool:
    return cfg.tracking.get("backend", "mlflow") == "mlflow" and cfg.get("registry", {}).get(
        "enabled", False
    )


def registry_name(cfg) -> str:
    return cfg.get("registry", {}).get("name") or f"deepaffinity-{cfg.data.name}"


def client(cfg):
    from mlflow import MlflowClient

    uri = resolve_tracking_uri(cfg.tracking.get("tracking_uri"))
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def rel_path(path: str | Path) -> str:
    """Repo-relative when possible, so no personal absolute paths end up in the registry."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def register_bundle(cfg, tracker, bundle: str | Path, extra_tags: dict | None = None):
    """Log the bundle's metadata to the current run and create a registry version from it.

    Returns {"name", "version"} and writes the same into the bundle's lineage.json."""
    bundle = Path(bundle)
    for name in META_FILES:
        if (bundle / name).exists():
            tracker.log_artifact(str(bundle / name), "model")

    c = client(cfg)
    name = registry_name(cfg)
    from mlflow.exceptions import MlflowException

    try:
        c.get_registered_model(name)
    except MlflowException:
        c.create_registered_model(
            name, description=f"DeepAffinity trained on {cfg.data.name}; see lineage tags"
        )
    lineage = read_bundle_lineage(bundle)
    # code / config / data lineage lives on the linked run (run_id); the version only adds
    # what the run cannot know: where the weights are, and later the gate decision + Hub copy
    tags = {"local_path": rel_path(bundle), **(extra_tags or {})}
    mv = c.create_model_version(
        name, source=f"runs:/{tracker.run_id}/model", run_id=tracker.run_id, tags=tags
    )
    info = {"name": name, "version": str(mv.version)}
    lineage["registry"] = info
    (bundle / "lineage.json").write_text(json.dumps(lineage, indent=1, default=str))
    return info


def version_by_alias(cfg, alias: str):
    from mlflow.exceptions import MlflowException

    try:
        return client(cfg).get_model_version_by_alias(registry_name(cfg), alias)
    except MlflowException:
        return None


def set_alias(cfg, info: dict[str, Any], alias: str) -> None:
    """Point `alias` (champion / challenger) at this version; MLflow moves it off the old one."""
    client(cfg).set_registered_model_alias(info["name"], alias, info["version"])


def bundle_for_version(cfg, mv) -> str:
    """Where to load a registry version's full weights from: local checkpoint or the Hub."""
    tags = mv.tags or {}
    local = tags.get("local_path")
    if local and Path(local).exists():
        return local
    if tags.get("hf_repo"):
        rev = tags.get("hf_revision")
        return f"{tags['hf_repo']}@{rev}" if rev else tags["hf_repo"]
    raise FileNotFoundError(
        f"{mv.name} v{mv.version}: weights not found locally ({local}) and not published; "
        "pass champion=<bundle path> or publish it with da-publish"
    )


def set_version_tags(cfg, info: dict[str, Any], tags: dict[str, Any]) -> None:
    c = client(cfg)
    for k, v in tags.items():
        c.set_model_version_tag(info["name"], info["version"], k, str(v))
