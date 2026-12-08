"""manifest.json next to every stage output: what produced it, from what, and basic stats."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from ..tracking import git_sha


def config_hash(section) -> str:
    data = (
        OmegaConf.to_container(section, resolve=True) if OmegaConf.is_config(section) else section
    )
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:12]


def warn(message: str) -> None:
    """Loud, non-fatal warning; also returned in manifests via `warnings`."""
    print(f"\n*** WARNING: {message}\n", file=sys.stderr)


def write_manifest(directory: Path, stage: str, payload: dict[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": stage,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        **payload,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def read_manifest(directory: Path) -> dict[str, Any]:
    path = Path(directory) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the preprocessing stage that creates it")
    return json.loads(path.read_text())
