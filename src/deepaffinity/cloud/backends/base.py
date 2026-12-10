"""What every cloud backend provides. Storage layout is the same everywhere:

<bucket>/data/processed/<name>/<version>/...   preprocessed data (da-cloud push-data)
<bucket>/models/<backbone folder>/...           pretrained backbone
<bucket>/runs/<run_name>/state/...              live copy of a job: mlflow.db, mlruns/,
                                                checkpoints/, eval/ (synced while it runs)
<bucket>/runs/<run_name>/status.json            written by the job: running / done / failed
"""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class JobRequest:
    config: str  # repo-relative experiment config, e.g. configs/fashion_5core_rndcutoff.yaml
    run_name: str
    overrides: list[str] = field(default_factory=list)
    evaluate: bool = True
    spot: bool = True
    flex: bool = False  # queue until GPUs are free (DWS flex-start), not preemptible
    image_tag: str = "latest"


def run_cmd(cmd: list[str], capture: bool = False) -> str:
    """Default command runner (tests swap in a fake)."""
    print("$ " + " ".join(cmd))
    out = subprocess.run(cmd, text=True, capture_output=capture)
    if out.returncode != 0:
        detail = (out.stderr or "").strip() if capture else "see the output above"
        raise SystemExit(f"command failed (exit {out.returncode}): {cmd[0]} {cmd[1]}\n{detail}")
    return out.stdout if capture else ""


class Backend(ABC):
    def __init__(self, env, runner=None) -> None:
        self.env = env
        self.run = runner or run_cmd

    @abstractmethod
    def build_image(self, tag: str, git: dict) -> str:
        """Build and push the training image; returns its URI."""

    @abstractmethod
    def push_data(self, local_dirs: dict[str, Path]) -> None:
        """Upload {bucket-relative path: local folder} (rsync: only changed files)."""

    @abstractmethod
    def submit(self, job: JobRequest) -> str:
        """Start a training job; returns the provider's job id."""

    @abstractmethod
    def status(self, job_id: str) -> str: ...

    @abstractmethod
    def logs(self, job_id: str) -> None: ...

    def image_exists(self, tag: str) -> bool:
        """Whether the training image with this tag was built (backends may override)."""
        return True

    @abstractmethod
    def pull_run(self, run_name: str, dest: Path) -> Path:
        """Download <bucket>/runs/<run_name>/ to dest; returns dest."""
