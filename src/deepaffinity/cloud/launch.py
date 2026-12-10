"""da-cloud: run experiments on a cloud GPU with the same configs as on the Mac.

    da-cloud build                          build + push the training image (Cloud Build)
    da-cloud push-data <config>             upload that config's data version + backbone
    da-cloud train <config> [-- k=v ...]    start one job (Spot by default)
    da-cloud sweep <config> <config> ...    one job per config, all in parallel
    da-cloud status [run ...]               state of submitted jobs
    da-cloud logs <run>                     stream a job's output
    da-cloud pull <run>                     checkpoints + eval + MLflow runs -> local, register

Common options: --provider gcp (default) and --env configs/env/<provider>.yaml.
Jobs submitted from this machine are listed in outputs/cloud/jobs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from ..config import load_config
from ..gitinfo import git_info
from ..preprocess.layout import Layout
from .backends import JobRequest, get_backend
from .env import load_env

JOBS = Path("outputs/cloud/jobs.jsonl")
PULLS = Path("outputs/cloud")


def _split(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def _jobs() -> list[dict]:
    if not JOBS.exists():
        return []
    return [json.loads(line) for line in JOBS.read_text().splitlines() if line.strip()]


def _latest(run_name: str) -> dict:
    jobs = [j for j in _jobs() if j["run_name"] == run_name]
    if not jobs:
        raise SystemExit(f"no job for run {run_name!r} in {JOBS}")
    return jobs[-1]


def _image_tag(git: dict, allow_dirty: bool) -> str:
    if git.get("sha") in (None, "unknown"):
        raise SystemExit(
            "not a git checkout: the image is tagged with the commit it was built from"
        )
    if git.get("dirty") and not allow_dirty:
        raise SystemExit(
            "uncommitted changes: the image and the job's lineage would not match your code. "
            "Commit first (or pass --allow-dirty)."
        )
    return git["sha"][:12]


# what the training image is built from (cloud/Dockerfile.train); other files never reach it
IMAGE_INPUTS = [
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "src",
    "configs",
    "cloud/Dockerfile.train",
]


def _reusable_tag(sha: str, backend, max_commits: int = 50) -> str | None:
    """Newest built image whose commit differs from `sha` only outside IMAGE_INPUTS
    (docs, lab book, results...), so a docs-only commit does not need a rebuild."""
    try:
        commits = subprocess.run(
            ["git", "rev-list", f"--max-count={max_commits}", sha],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    for c in commits[1:]:
        same = (
            subprocess.run(
                ["git", "diff", "--quiet", c, sha, "--", *IMAGE_INPUTS], capture_output=True
            ).returncode
            == 0
        )
        if not same:
            return None  # image inputs changed at or after this commit: older ones differ too
        if backend.image_exists(c[:12]):
            return c[:12]
    return None


# ---- commands ----------------------------------------------------------------------------------
def cmd_build(a, backend) -> None:
    git = git_info()
    uri = backend.build_image(_image_tag(git, a.allow_dirty), git)
    print(f"built {uri} (and :latest)")


def cmd_push_data(a, backend) -> None:
    cfg = load_config(a.config, a.overrides)
    data = Layout.from_cfg(cfg).root
    if not (data / "train" / "manifest.json").exists():
        raise SystemExit(f"{data} is not preprocessed: make preprocess CONFIG={a.config}")
    dirs = {f"data/processed/{cfg.data.name}/{cfg.data.version}": data}
    if not cfg.model.get("random_init"):
        from ..features.backbone import ensure_backbone

        dirs[f"models/{Path(cfg.model.backbone).name}"] = Path(ensure_backbone(cfg.model))
    backend.push_data(dirs)


def _submit(a, backend, config: str) -> dict:
    cfg = load_config(config, a.overrides)
    git = git_info()
    tag = a.tag or _image_tag(git, a.allow_dirty)
    if not a.tag and not backend.image_exists(tag):
        reuse = _reusable_tag(git["sha"], backend)
        if reuse:
            print(
                f"no image for {tag}; reusing {reuse} (only files outside the image changed since)"
            )
            tag = reuse
    if not backend.image_exists(tag):
        raise SystemExit(
            f"no training image tagged {tag}: run `da-cloud build` (images are tagged with the "
            "commit they were built from), or pass --tag <an existing tag>"
        )
    job = JobRequest(
        config=config,
        run_name=a.run_name or cfg.run_name,
        overrides=a.overrides,
        evaluate=not a.no_evaluate,
        spot=False if (a.no_spot or a.flex) else bool(backend.env.get("spot", True)),
        flex=a.flex,
        image_tag=tag,
    )
    job_id = backend.submit(job)
    rec = {
        "run_name": job.run_name,
        "job_id": job_id,
        "provider": a.provider,
        "config": config,
        "overrides": a.overrides,
        "image_tag": tag,
        "spot": job.spot,
        "flex": job.flex,
        "git_sha": git.get("sha"),
        "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    with JOBS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"submitted {job.run_name}: {job_id}")
    if hasattr(backend, "console_url"):
        print(f"  console: {backend.console_url(job_id)}")
    print(f"  follow:  da-cloud logs {job.run_name}   |   when done: da-cloud pull {job.run_name}")
    return rec


def cmd_train(a, backend) -> None:
    _submit(a, backend, a.config)


def cmd_sweep(a, backend) -> None:
    if a.run_name:
        raise SystemExit("--run-name is per job; sweeps use each config's run_name")
    for c in a.configs:
        _submit(a, backend, c)


def cmd_status(a, backend) -> None:
    runs = a.runs or list(dict.fromkeys(j["run_name"] for j in _jobs()))
    for r in runs:
        j = _latest(r)
        print(f"{r:45s} {backend.status(j['job_id'])}   (submitted {j['submitted']})")


def cmd_logs(a, backend) -> None:
    backend.logs(_latest(a.run)["job_id"])


def cmd_pull(a, backend) -> None:
    from .. import registry
    from ..tracking import tracking_uri
    from .mlflow_import import import_runs
    from .sync import mirror

    job = _latest(a.run)
    raw = backend.pull_run(a.run, PULLS / a.run)
    status = json.loads((raw / "status.json").read_text()) if (raw / "status.json").exists() else {}
    print(f"job state: {status.get('state', 'unknown')}")
    state = raw / "state"
    cfg = load_config(job["config"], job["overrides"])
    ck = Path(cfg.train.output_dir)
    n = mirror(state / "checkpoints", ck, skip=(".tmp", "resume.pt"))
    if (state / "eval").exists():
        mirror(state / "eval", Path(cfg.eval.output_dir))
    print(f"checkpoints -> {ck} ({n} files), eval -> {cfg.eval.output_dir}")
    if status.get("state") != "done":
        print("not finished: MLflow import and registration happen on a pull after it is done")
        return
    uri = tracking_uri(cfg)
    imported = import_runs(
        state, uri, {"cloud.job_id": job["job_id"], "cloud.provider": a.provider}
    )
    train_runs = [r for r in imported if r["stage"] == "train"]
    final = ck / "final"
    if a.no_register or not registry.enabled(cfg) or not train_runs or not final.exists():
        return
    if json.loads((final / "lineage.json").read_text()).get("registry"):
        print("already registered")
        return
    import mlflow

    from ..tracking import setup_mlflow

    setup_mlflow(cfg)
    with mlflow.start_run(run_id=train_runs[-1]["dest"]):
        info = registry.register_bundle(cfg, final)
    print(f"registered {info['name']} version {info['version']}; next: da-gate {job['config']}")


def main(argv: list[str] | None = None) -> None:
    argv, overrides = _split(list(sys.argv[1:] if argv is None else argv))
    p = argparse.ArgumentParser(prog="da-cloud", description=__doc__.split("\n\n")[0])
    p.add_argument("--provider", default="gcp")
    p.add_argument("--env", default=None, help="default configs/env/<provider>.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--allow-dirty", action="store_true")
    d = sub.add_parser("push-data")
    d.add_argument("config")
    for name in ("train", "sweep"):
        t = sub.add_parser(name)
        if name == "train":
            t.add_argument("config")
        else:
            t.add_argument("configs", nargs="+")
        t.add_argument("--run-name", default=None)
        t.add_argument(
            "--no-spot", action="store_true", help="on-demand VM (dearer, no preemption)"
        )
        t.add_argument(
            "--flex",
            action="store_true",
            help="wait until a GPU is free, then run without preemption (when the region is full)",
        )
        t.add_argument("--no-evaluate", action="store_true")
        t.add_argument("--tag", default=None, help="image tag (default: current commit)")
        t.add_argument("--allow-dirty", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("runs", nargs="*")
    lg = sub.add_parser("logs")
    lg.add_argument("run")
    pl = sub.add_parser("pull")
    pl.add_argument("run")
    pl.add_argument("--no-register", action="store_true")
    a = p.parse_args(argv)
    a.overrides = overrides
    backend = get_backend(a.provider, load_env(a.provider, a.env))
    {
        "build": cmd_build,
        "push-data": cmd_push_data,
        "train": cmd_train,
        "sweep": cmd_sweep,
        "status": cmd_status,
        "logs": cmd_logs,
        "pull": cmd_pull,
    }[a.cmd](a, backend)


if __name__ == "__main__":
    main()
