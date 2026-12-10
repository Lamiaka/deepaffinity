"""Google Cloud: Vertex AI custom jobs, Cloud Storage, Artifact Registry, Cloud Build.

Everything goes through the `gcloud` CLI (install the Google Cloud SDK and `gcloud auth login`),
so no Google Python libraries are needed on your Mac. Inside a job the bucket is mounted at
/gcs/<bucket> (Cloud Storage FUSE), which is how the job reads data and writes results.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from .base import Backend, JobRequest

CLOUDBUILD = "cloud/gcp/cloudbuild.yaml"


class GCPBackend(Backend):
    @property
    def _base(self) -> list[str]:
        return [f"--project={self.env.project}", f"--region={self.env.region}"]

    @property
    def bucket_uri(self) -> str:
        return f"gs://{self.env.bucket}"

    # ---- image -------------------------------------------------------------------------------
    def build_image(self, tag: str, git: dict) -> str:
        subs = {
            "_IMAGE": self.env.image,
            "_TAG": tag,
            "_GIT_SHA": git.get("sha") or "unknown",
            "_GIT_BRANCH": git.get("branch") or "",
            "_GIT_DIRTY": str(bool(git.get("dirty"))).lower(),
        }
        self.run(
            [
                "gcloud",
                "builds",
                "submit",
                f"--project={self.env.project}",
                f"--config={CLOUDBUILD}",
                "--substitutions=" + ",".join(f"{k}={v}" for k, v in subs.items()),
                ".",
            ]
        )
        return f"{self.env.image}:{tag}"

    # ---- data --------------------------------------------------------------------------------
    def push_data(self, local_dirs: dict[str, Path]) -> None:
        for rel, local in local_dirs.items():
            self.run(
                [
                    "gcloud",
                    "storage",
                    "rsync",
                    "--recursive",
                    f"--project={self.env.project}",
                    str(local),
                    f"{self.bucket_uri}/{rel}",
                ]
            )

    # ---- jobs --------------------------------------------------------------------------------
    def job_spec(self, job: JobRequest) -> dict:
        """CustomJobSpec for `gcloud ai custom-jobs create --config` (camelCase keys)."""
        m = self.env.machine
        machine = {"machineType": m.type}
        if m.get("accelerator"):
            machine |= {
                "acceleratorType": m.accelerator,
                "acceleratorCount": int(m.get("count", 1)),
            }
        args = [
            "--config",
            job.config,
            "--run-name",
            job.run_name,
            "--bucket-dir",
            f"/gcs/{self.env.bucket}",
            "--sync-minutes",
            str(self.env.get("sync_minutes", 10)),
        ]
        if job.evaluate:
            args.append("--evaluate")
        overrides = list(self.env.get("overrides") or []) + list(job.overrides)
        if overrides:
            args += ["--", *overrides]
        container = {
            "imageUri": f"{self.env.image}:{job.image_tag}",
            "command": ["da-cloud-entry"],
            "args": args,
        }
        if uri := self.env.get("mlflow_tracking_uri"):
            container["env"] = [{"name": "MLFLOW_TRACKING_URI", "value": uri}]
        spec = {
            "workerPoolSpecs": [
                {
                    "machineSpec": machine,
                    "replicaCount": 1,
                    "diskSpec": {
                        "bootDiskType": "pd-ssd",
                        "bootDiskSizeGb": int(self.env.get("disk_gb", 200)),
                    },
                    "containerSpec": container,
                }
            ],
            "scheduling": {
                "strategy": "FLEX_START" if job.flex else "SPOT" if job.spot else "STANDARD",
                "timeout": f"{int(float(self.env.get('timeout_hours', 48)) * 3600)}s",
            },
        }
        if job.flex:
            # Dynamic Workload Scheduler: the job waits (no cost) until an L4 is free, then runs
            # like an on-demand VM (not preempted). Uses the *preemptible* GPU quota in name.
            wait_h = float(self.env.get("max_wait_hours", 24))
            spec["scheduling"]["maxWaitDuration"] = f"{int(wait_h * 3600)}s"
        if sa := self.env.get("service_account"):
            spec["serviceAccount"] = sa
        return spec

    def submit(self, job: JobRequest) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(self.job_spec(job), f, sort_keys=False)
        out = self.run(
            [
                "gcloud",
                "ai",
                "custom-jobs",
                "create",
                *self._base,
                f"--display-name={job.run_name}",
                f"--config={f.name}",
                "--format=json",
            ],
            capture=True,
        )
        try:
            return json.loads(out)["name"]
        except (ValueError, KeyError, TypeError):
            return out.strip()

    def status(self, job_id: str) -> str:
        out = self.run(
            ["gcloud", "ai", "custom-jobs", "describe", job_id, *self._base, "--format=json"],
            capture=True,
        )
        d = json.loads(out)
        err = d.get("error", {}).get("message")
        return d.get("state", "?") + (f" ({err})" if err else "")

    def logs(self, job_id: str) -> None:
        self.run(["gcloud", "ai", "custom-jobs", "stream-logs", job_id, *self._base])

    def image_exists(self, tag: str) -> bool:
        try:
            self.run(
                [
                    "gcloud",
                    "artifacts",
                    "docker",
                    "images",
                    "describe",
                    f"{self.env.image}:{tag}",
                    "--format=value(image_summary.digest)",
                ],
                capture=True,
            )
        except SystemExit:
            return False
        return True

    def console_url(self, job_id: str) -> str:
        jid = job_id.rsplit("/", 1)[-1]
        return (
            f"https://console.cloud.google.com/vertex-ai/locations/{self.env.region}"
            f"/training/{jid}/cpu?project={self.env.project}"
        )

    def pull_run(self, run_name: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        self.run(
            [
                "gcloud",
                "storage",
                "rsync",
                "--recursive",
                f"--project={self.env.project}",
                f"{self.bucket_uri}/runs/{run_name}",
                str(dest),
            ]
        )
        return dest
