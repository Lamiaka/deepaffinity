"""Cloud jobs without a cloud: a temp folder plays the mounted bucket (/gcs/<bucket>).

Checks the job spec sent to Vertex AI, the in-container entry (train -> evaluate -> sync),
a preempted job resuming on a fresh machine from what it synced, importing the job's MLflow
runs into a local store, and `da-cloud train` / `pull` with gcloud replaced by a fake.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch
from mlflow import MlflowClient
from omegaconf import OmegaConf

from deepaffinity.cloud import launch
from deepaffinity.cloud.backends import JobRequest
from deepaffinity.cloud.backends.gcp import GCPBackend
from deepaffinity.cloud.entry import run_job
from deepaffinity.cloud.env import load_env
from deepaffinity.cloud.mlflow_import import SOURCE_TAG, import_runs
from deepaffinity.config import load_config
from deepaffinity.preprocess import common
from deepaffinity.preprocess import eval as prep_eval
from deepaffinity.preprocess import train as prep_train
from deepaffinity.training import train as train_mod

ROOT = Path(__file__).resolve().parents[1]
SMOKE = str(ROOT / "configs/smoke.yaml")
FAST = ["train.max_steps=20", "train.resume_every=10", "train.device=cpu", "train.log_every=5"]

ENV = OmegaConf.create(
    {
        "provider": "gcp",
        "project": "proj",
        "region": "europe-west4",
        "bucket": "bkt",
        "image": "europe-west4-docker.pkg.dev/proj/deepaffinity/train",
        "service_account": "sa@proj.iam.gserviceaccount.com",
        "machine": {"type": "g2-standard-8", "accelerator": "NVIDIA_L4", "count": 1},
        "spot": True,
        "overrides": ["train.log_every=50"],
    }
)


@pytest.fixture(autouse=True)
def job_tracks_locally(monkeypatch):
    """conftest points MLFLOW_TRACKING_URI at a sandbox; a real job has no such variable and
    tracks into its own mlflow.db, which is what these tests check."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.fixture(scope="module")
def bucket(tmp_path_factory):
    """A fake bucket holding preprocessed smoke data at data/processed/<name>/<version>."""
    b = tmp_path_factory.mktemp("bucket")
    cfg = load_config(SMOKE, [f"data.root={b}/data/processed"])
    common.run(cfg)
    prep_train.run(cfg)
    prep_eval.run(cfg)
    return b


def test_job_spec_for_vertex():
    spec = GCPBackend(ENV).job_spec(
        JobRequest("configs/x.yaml", "run-x", overrides=["train.lr=1e-4"], spot=True)
    )
    pool = spec["workerPoolSpecs"][0]
    assert pool["machineSpec"] == {
        "machineType": "g2-standard-8",
        "acceleratorType": "NVIDIA_L4",
        "acceleratorCount": 1,
    }
    c = pool["containerSpec"]
    assert c["imageUri"].endswith("/train:latest") and c["command"] == ["da-cloud-entry"]
    assert c["args"][:6] == [
        "--config",
        "configs/x.yaml",
        "--run-name",
        "run-x",
        "--bucket-dir",
        "/gcs/bkt",
    ]
    assert c["args"][-3:] == ["--", "train.log_every=50", "train.lr=1e-4"]  # env first, yours win
    assert spec["scheduling"]["strategy"] == "SPOT"
    assert spec["serviceAccount"] == "sa@proj.iam.gserviceaccount.com"
    assert (
        GCPBackend(ENV).job_spec(JobRequest("c", "r", spot=False))["scheduling"]["strategy"]
        == "STANDARD"
    )
    flex = GCPBackend(ENV).job_spec(JobRequest("c", "r", flex=True))["scheduling"]
    assert flex["strategy"] == "FLEX_START" and flex["maxWaitDuration"] == "86400s"


def test_env_placeholders_are_refused(tmp_path):
    p = tmp_path / "gcp.yaml"
    # the real configs/env/gcp.yaml is filled in, so put a placeholder back into a copy
    env = OmegaConf.load(ROOT / "configs/env/gcp.yaml")
    env.bucket = "YOUR_BUCKET"
    OmegaConf.save(env, p)
    with pytest.raises(SystemExit, match="fill in"):
        load_env("gcp", p)


def test_entry_trains_evaluates_and_syncs(bucket, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    final = run_job(SMOKE, "cloud-a", bucket, tmp_path / "vm", FAST, evaluate=True, sync_minutes=60)
    state = bucket / "runs/cloud-a/state"
    assert final.name == "final" and (state / "checkpoints/final/heads.pt").exists()
    assert (state / "eval/results.json").exists() and (state / "mlflow.db").exists()
    assert not (state / "checkpoints/resume.pt").exists()  # removed when training finished
    status = json.loads((bucket / "runs/cloud-a/status.json").read_text())
    assert status["state"] == "done"
    runs = MlflowClient(f"sqlite:///{state}/mlflow.db").search_runs(["1"])
    assert {r.data.tags["stage"] for r in runs} == {"train", "eval"}


def test_preempted_job_resumes_on_a_new_machine(bucket, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = train_mod.save_resume_state

    def save_then_die(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt  # the Spot VM goes away right after a resume point

    monkeypatch.setattr(train_mod, "save_resume_state", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        run_job(SMOKE, "cloud-b", bucket, tmp_path / "vm1", FAST, sync_minutes=60)
    monkeypatch.setattr(train_mod, "save_resume_state", real)
    state = bucket / "runs/cloud-b/state"
    assert (state / "checkpoints/resume.pt").exists()
    assert json.loads((bucket / "runs/cloud-b/status.json").read_text())["state"] == "failed"
    first_run = torch.load(state / "checkpoints/resume.pt", weights_only=False)["run_id"]

    run_job(SMOKE, "cloud-b", bucket, tmp_path / "vm2", FAST, sync_minutes=60)  # new VM, empty disk
    lineage = json.loads((state / "checkpoints/final/lineage.json").read_text())
    assert lineage["step"] == 20 and lineage["mlflow_run_id"] == first_run  # same MLflow run


def test_import_runs_into_local_store(bucket, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_job(SMOKE, "cloud-c", bucket, tmp_path / "vm", FAST, evaluate=True, sync_minutes=60)
    state = tmp_path / "pulled"
    shutil.copytree(bucket / "runs/cloud-c/state", state)
    dest = f"sqlite:///{tmp_path}/local.db"
    first = import_runs(state, dest)
    again = import_runs(state, dest)
    assert {r["dest"] for r in first} == {r["dest"] for r in again}  # no duplicates
    client = MlflowClient(dest)
    tr = next(r for r in first if r["stage"] == "train")
    run = client.get_run(tr["dest"])
    src = MlflowClient(f"sqlite:///{state}/mlflow.db").get_run(tr["source"])
    assert run.data.params == src.data.params
    assert run.data.tags[SOURCE_TAG] == tr["source"]
    assert len(client.get_metric_history(tr["dest"], "train/loss")) == 4  # steps 5,10,15,20
    assert client.list_artifacts(tr["dest"], "lineage")


def test_da_cloud_train_and_pull_with_fake_gcloud(bucket, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake(cmd, capture=False):
        calls.append(cmd)
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "create"]:
            return json.dumps({"name": "projects/1/locations/europe-west4/customJobs/42"})
        if cmd[:3] == ["gcloud", "storage", "rsync"] and cmd[-2].startswith("gs://bkt/runs/"):
            shutil.copytree(bucket / "runs" / Path(cmd[-2]).name, cmd[-1], dirs_exist_ok=True)
        return ""

    monkeypatch.setattr(launch, "get_backend", lambda p, env: GCPBackend(ENV, fake))
    monkeypatch.setattr(launch, "load_env", lambda p, e: ENV)
    monkeypatch.setattr(launch, "git_info", lambda: {"sha": "abc123def4567890", "dirty": False})
    ovr = [
        f"tracking.tracking_uri=sqlite:///{tmp_path}/local.db",
        "registry.enabled=true",
        f"train.output_dir={tmp_path}/checkpoints/cloud-d",
        f"eval.output_dir={tmp_path}/eval",
    ]
    launch.main(["train", SMOKE, "--run-name", "cloud-d", "--", *ovr])
    job = json.loads(Path("outputs/cloud/jobs.jsonl").read_text().splitlines()[-1])
    assert job["job_id"].endswith("/42") and job["image_tag"] == "abc123def456"
    create = next(c for c in calls if c[:4] == ["gcloud", "ai", "custom-jobs", "create"])
    assert "--display-name=cloud-d" in create

    # the job itself (what Vertex would run), then pull it back
    run_job(SMOKE, "cloud-d", bucket, tmp_path / "vm", FAST + ovr, evaluate=True, sync_minutes=60)
    monkeypatch.chdir(tmp_path)
    launch.main(["pull", "cloud-d"])
    assert (tmp_path / "checkpoints/cloud-d/final/heads.pt").exists()
    assert (tmp_path / "eval/results.json").exists()
    lineage = json.loads((tmp_path / "checkpoints/cloud-d/final/lineage.json").read_text())
    assert lineage["registry"]["version"] == "1"


def test_build_refuses_uncommitted_changes(monkeypatch):
    monkeypatch.setattr(launch, "load_env", lambda p, e: ENV)
    monkeypatch.setattr(launch, "git_info", lambda: {"sha": "abc", "dirty": True})
    with pytest.raises(SystemExit, match="uncommitted"):
        launch.main(["build"])


def test_train_refuses_missing_image(monkeypatch):
    calls = []

    def fake(cmd, capture=False):
        calls.append(cmd)
        if cmd[:4] == ["gcloud", "artifacts", "docker", "images"]:
            raise SystemExit("command failed (exit 1): gcloud artifacts\nNOT_FOUND")
        return ""

    monkeypatch.setattr(launch, "get_backend", lambda p, env: GCPBackend(ENV, fake))
    monkeypatch.setattr(launch, "load_env", lambda p, e: ENV)
    monkeypatch.setattr(launch, "git_info", lambda: {"sha": "abc123def4567890", "dirty": False})
    with pytest.raises(SystemExit, match="no training image tagged abc123def456"):
        launch.main(["train", SMOKE])
    assert not any(c[:3] == ["gcloud", "ai", "custom-jobs"] for c in calls)
