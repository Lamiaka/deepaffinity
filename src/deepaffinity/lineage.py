"""Lineage: everything needed to say exactly what produced a model or a result.

A lineage record ties together
  code     git commit (and whether the tree had uncommitted changes)
  config   the fully resolved config, including command-line overrides, and its hash
  data     each preprocessing stage's manifest plus a content hash of its output files
  env      Python and key package versions
  run      the tracking run id (filled in by the caller)

It is written into every model bundle (lineage.json + config.yaml), logged to the tracking
run, and copied onto the model registry version and the published model card, so any number
in a report can be traced back to code, config and data. Paths are repo-relative.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .preprocess.manifest import file_hashes, file_sha256  # noqa: F401  (re-exported)

LINEAGE_VERSION = 1

# files whose bytes define a stage's output (hashed); manifests are copied as they are
STAGE_FILES = {
    "common": ["events.parquet"],
    "train": ["shards.parquet", "labels.json"],
    "eval": ["users.parquet"],
    "infer": ["histories.parquet"],
}


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def git_info() -> dict[str, Any]:
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": sha or "unknown",
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "remote": _git("config", "--get", "remote.origin.url"),
    }


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("deepaffinity", "torch", "transformers", "tokenizers", "mlflow", "mlflow-skinny"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def resolved_config(cfg) -> dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)


def config_yaml(cfg) -> str:
    return OmegaConf.to_yaml(OmegaConf.create(resolved_config(cfg)))


def stage_lineage(stage_dir: Path, files: list[str]) -> dict[str, Any] | None:
    """A stage's manifest plus its output hashes, read from the manifest (hashed once by
    preprocessing; see preprocess.manifest.file_hashes)."""
    manifest = stage_dir / "manifest.json"
    if not manifest.exists():
        return None
    hashes = file_hashes(stage_dir, files)
    m = json.loads(manifest.read_text())
    m.pop("files", None)  # same information as out["files"]
    return {"manifest": m, "files": hashes}


def data_lineage(layout, stages: list[str], eval_policies: list[str] | None = None) -> dict:
    """Manifests + output hashes for the named stages of one data folder (Layout)."""
    out: dict[str, Any] = {"root": str(layout.root)}
    for stage in stages:
        if stage == "eval":
            ev = stage_lineage(layout.root / "eval", STAGE_FILES["eval"])
            if ev is not None:
                ev["policies"] = {
                    name: stage_lineage(layout.eval_dir(name), ["examples.parquet"])
                    for name in (eval_policies or [])
                }
            out["eval"] = ev
        else:
            out[stage] = stage_lineage(layout.root / stage, STAGE_FILES[stage])
    return out


def eval_set_id(data: dict) -> str | None:
    """Short id of an evaluation set (users, cutoffs and every policy's examples): two results
    are comparable only if they share it."""
    ev = (data or {}).get("eval")
    if not ev:
        return None
    parts = [ev["files"].get("users.parquet", {}).get("sha256", "")]
    for name, pol in sorted((ev.get("policies") or {}).items()):
        if pol:
            parts.append(name + ":" + pol["files"].get("examples.parquet", {}).get("sha256", ""))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def build_lineage(cfg, layout, stage: str, stages: list[str], **extra) -> dict[str, Any]:
    from .preprocess.manifest import config_hash

    policies = [
        p["name"] for p in resolved_config(cfg).get("preprocess", {}).get("eval_policies", [])
    ]
    data = data_lineage(layout, stages, policies)
    record = {
        "lineage_version": LINEAGE_VERSION,
        "stage": stage,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_name": cfg.get("run_name"),
        "git": git_info(),
        "config_hash": config_hash(cfg),
        "data": data,
        "env": package_versions(),
        **extra,
    }
    if "eval" in stages:
        record["eval_set_id"] = eval_set_id(data)
    return record


def summary_tags(lineage: dict[str, Any]) -> dict[str, str]:
    """Flat key/value view for tracking-run and registry tags."""
    data = lineage.get("data", {})
    tags = {
        "git_sha": lineage["git"]["sha"],
        "git_dirty": str(lineage["git"]["dirty"]),
        "config_hash": lineage["config_hash"],
        "data.root": data.get("root", ""),
    }
    for stage in ("common", "train", "eval"):
        st = data.get(stage)
        if st:
            tags[f"data.{stage}.created"] = st["manifest"].get("created", "")
            for name, f in st["files"].items():
                tags[f"data.{stage}.{name}.sha256"] = f["sha256"][:16]
    for key in ("eval_set_id", "mlflow_run_id"):
        if lineage.get(key):
            tags[key] = str(lineage[key])
    return tags


def read_bundle_lineage(bundle: str | Path) -> dict[str, Any]:
    p = Path(bundle) / "lineage.json"
    return json.loads(p.read_text()) if p.exists() else {}
