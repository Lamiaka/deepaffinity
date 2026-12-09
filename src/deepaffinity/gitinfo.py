"""The one place that asks git which code is running (used by lineage and manifests)."""

from __future__ import annotations

import os
import subprocess
from typing import Any


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def git_info() -> dict[str, Any]:
    """Commit, branch, whether tracked files have uncommitted changes, and the remote.
    Inside a container without .git (cloud jobs) the image's build args fill in: DA_GIT_SHA,
    DA_GIT_BRANCH, DA_GIT_DIRTY ("true"/"false")."""
    sha = _git("rev-parse", "HEAD")
    if sha is None and os.environ.get("DA_GIT_SHA"):
        dirty = os.environ.get("DA_GIT_DIRTY")
        return {
            "sha": os.environ["DA_GIT_SHA"],
            "branch": os.environ.get("DA_GIT_BRANCH"),
            "dirty": None if dirty is None else dirty.lower() == "true",
            "remote": None,
        }
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": sha or "unknown",
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "remote": _git("config", "--get", "remote.origin.url"),
    }


def git_sha() -> str:
    return _git("rev-parse", "HEAD") or os.environ.get("DA_GIT_SHA") or "unknown"
