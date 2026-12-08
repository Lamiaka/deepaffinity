"""Publish a trained bundle to the Hugging Face Hub, with a generated model card and lineage.

    da-publish configs/x.yaml hub.repo_id=<hf-user>/deepaffinity-fashion [checkpoint=<bundle>]

Defaults: checkpoint = train.output_dir/final, results = eval.output_dir/results.json,
gate report = gate.output_dir/gate_report.json (each used if it exists). The upload includes
lineage.json and config.yaml from the bundle. The Hub commit id is written back to the bundle's
registry version as tags hf_repo / hf_revision, so the registry, the Hub and the training run
all point at each other. Requires `huggingface-cli login` or HF_TOKEN.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from . import registry
from .config import load_config
from .lineage import read_bundle_lineage
from .modelcard import render


def push(
    checkpoint: str,
    repo_id: str,
    private: bool = True,
    results: str | None = None,
    gate_report: str | None = None,
) -> dict:
    """Upload the bundle (+ results / gate report if given). Returns {"url", "revision"}."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as extra:
        extra = Path(extra)
        (extra / "README.md").write_text(render(checkpoint, repo_id, results, gate_report))
        for src, name in ((results, "results.json"), (gate_report, "gate_report.json")):
            if src and Path(src).exists():
                shutil.copy(src, extra / name)
        api.upload_folder(folder_path=checkpoint, repo_id=repo_id, commit_message="model bundle")
        info = api.upload_folder(
            folder_path=str(extra), repo_id=repo_id, commit_message="model card and results"
        )
    return {"url": f"https://huggingface.co/{repo_id}", "revision": info.oid}


def _existing(path: str | None) -> str | None:
    return path if path and Path(path).exists() else None


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    repo_id = cfg.get("hub", {}).get("repo_id")
    if not repo_id:
        raise SystemExit("set hub.repo_id=<hf-user>/<name> (in the config or on the command line)")
    checkpoint = cfg.get("checkpoint") or f"{cfg.train.output_dir}/final"
    results = _existing(cfg.get("results") or f"{cfg.eval.output_dir}/results.json")
    gate_report = _existing(
        cfg.get("gate_report") or f"{cfg.get('gate', {}).get('output_dir', '')}/gate_report.json"
    )
    out = push(checkpoint, repo_id, cfg.hub.get("private", True), results, gate_report)
    print(f"{out['url']}  revision {out['revision']}")
    reg = read_bundle_lineage(checkpoint).get("registry")
    if reg and registry.enabled(cfg):
        registry.set_version_tags(
            cfg, reg, {"hf_repo": repo_id, "hf_revision": out["revision"], "hf_url": out["url"]}
        )
        print(f"tagged {reg['name']} v{reg['version']} with the Hub revision")


if __name__ == "__main__":
    main()
