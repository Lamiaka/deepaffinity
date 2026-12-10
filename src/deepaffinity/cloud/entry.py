"""da-cloud-entry: what a cloud job runs inside the training image.

    da-cloud-entry --config configs/x.yaml --run-name R --bucket-dir /gcs/<bucket> [--evaluate]
                   [--sync-minutes 10] [-- key=value overrides]

1. restore  <bucket>/runs/R/state -> local work dir (a restarted Spot job picks up its
            resume.pt, MLflow run and finished bundles)
2. train    the normal da-train, with data and backbone read from the mounted bucket and
            checkpoints + MLflow written locally (sqlite needs a real disk); training resumes
            automatically when a resume.pt was restored, and is skipped if `final` exists
3. evaluate optional: the normal da-evaluate on the final bundle
4. sync     local work dir -> <bucket>/runs/R/state every few minutes and at the end;
            <bucket>/runs/R/status.json says running / done / failed

The registry is off inside jobs: `da-cloud pull` registers the model in YOUR local MLflow.
Nothing here is GCP-specific except the default mount path, so other providers reuse it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from ..config import load_config
from .sync import PeriodicMirror, mirror


def job_overrides(cfg, run_name: str, bucket: Path, work: Path) -> list[str]:
    """Where a cloud job reads and writes: data and backbone from the bucket, the rest local."""
    out = [
        f"run_name={run_name}",
        f"data.root={bucket}/data/processed",
        f"train.output_dir={work}/checkpoints",
        f"eval.output_dir={work}/eval",
        f"tracking.tracking_uri=sqlite:///{work}/mlflow.db",
        "registry.enabled=false",
    ]
    if not cfg.model.get("random_init"):
        out.append(f"model.backbone={bucket}/models/{Path(cfg.model.backbone).name}")
    return out


def _status(path: Path, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields}, indent=1))


def run_job(
    config: str,
    run_name: str,
    bucket: Path,
    work: Path,
    overrides: list[str],
    evaluate: bool = False,
    sync_minutes: float = 10,
) -> Path:
    from ..evaluation import evaluate as eval_mod
    from ..training import train as train_mod

    run_dir = bucket / "runs" / run_name
    state = run_dir / "state"
    status = run_dir / "status.json"
    work.mkdir(parents=True, exist_ok=True)
    restored = mirror(state, work)
    if restored:
        print(f"[entry] restored {restored} files from {state}", flush=True)

    config = str(Path(config).resolve())
    user = list(overrides)
    base = load_config(config, user)
    ovr = user + job_overrides(base, run_name, bucket, work)  # locations are the job's to set
    final = work / "checkpoints" / "final"
    resume = work / "checkpoints" / "resume.pt"
    os.chdir(work)  # MLflow puts run artefacts in ./mlruns next to mlflow.db
    _status(status, state="running", config=config, overrides=ovr, restored_files=restored)
    try:
        with PeriodicMirror(work, state, sync_minutes):
            if (final / "heads.pt").exists():
                print(f"[entry] {final} exists: training already finished", flush=True)
            else:
                extra = ["train.resume=true"] if resume.exists() else []
                if extra:
                    print(f"[entry] resuming from {resume}", flush=True)
                train_mod.train(load_config(config, ovr + extra))
            if evaluate and not (work / "eval" / "results.json").exists():
                eval_mod.main([config, *ovr, f"checkpoint={final}"])
    except BaseException as e:
        _status(status, state="failed", error=repr(e), traceback=traceback.format_exc()[-4000:])
        # one fixed line per outcome: cloud/gcp/alerts.sh e-mails on these
        print(f"[entry] JOB FAILED run={run_name}: {e!r}", flush=True)
        raise
    _status(status, state="done", final=str(final), evaluated=evaluate)
    print(f"[entry] JOB DONE run={run_name}", flush=True)
    return final


def gpu_report() -> None:
    """Print what the job sees of the GPU, so driver problems show up in the first log lines."""
    import shutil
    import subprocess

    import torch

    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        print(out.stdout or out.stderr, flush=True)
    else:
        print("[entry] nvidia-smi not found (no driver mounted at /usr/local/nvidia?)", flush=True)
    cuda = torch.cuda.is_available()
    print(
        f"[entry] torch {torch.__version__}, built for CUDA {torch.version.cuda}, "
        f"cuda available: {cuda}" + (f", device: {torch.cuda.get_device_name(0)}" if cuda else ""),
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    overrides: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, overrides = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(prog="da-cloud-entry")
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--bucket-dir", required=True, help="mounted bucket, e.g. /gcs/my-bucket")
    p.add_argument("--work-dir", default="/tmp/da-run")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--sync-minutes", type=float, default=10)
    a = p.parse_args(argv)
    gpu_report()
    run_job(
        a.config,
        a.run_name,
        Path(a.bucket_dir),
        Path(a.work_dir),
        overrides,
        evaluate=a.evaluate,
        sync_minutes=a.sync_minutes,
    )


if __name__ == "__main__":
    main()
