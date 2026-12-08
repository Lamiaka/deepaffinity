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


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    """Content hash plus the size/mtime it was computed for (to detect later changes)."""
    st = path.stat()
    return {"sha256": file_sha256(path), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def write_manifest(
    directory: Path, stage: str, payload: dict[str, Any], files: list[str] | None = None
) -> dict[str, Any]:
    """`files`: output files of this stage (in `directory`) to hash ONCE, here, so lineage can
    read their hashes instead of re-reading GBs of data on every train / evaluate / gate."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": stage,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        **payload,
    }
    if files:
        manifest["files"] = {
            n: file_record(directory / n) for n in files if (directory / n).exists()
        }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def file_hashes(directory: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    """{name: {sha256, bytes}} for a stage's output files, from its manifest when the file is
    unchanged since (same size and mtime); otherwise hashed now and written back to the
    manifest, so data built before hashes were recorded pays the cost once."""
    path = Path(directory) / "manifest.json"
    manifest = json.loads(path.read_text())
    recorded = manifest.get("files", {})
    out, updated = {}, False
    for name in files:
        p = Path(directory) / name
        if not p.exists():
            continue
        st, rec = p.stat(), recorded.get(name)
        if not (rec and rec["bytes"] == st.st_size and rec["mtime_ns"] == st.st_mtime_ns):
            if rec:
                warn(f"{p} changed after preprocessing wrote its manifest; re-hashing it")
            print(f"hashing {p} ({st.st_size / 1e9:.2f} GB) once for lineage...", file=sys.stderr)
            rec = recorded[name] = file_record(p)
            updated = True
        out[name] = {"sha256": rec["sha256"], "bytes": rec["bytes"]}
    if updated:
        manifest["files"] = recorded
        path.write_text(json.dumps(manifest, indent=1, default=str))
    return out


def _jsonable(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def guard_overwrite(directory: Path, expected: dict[str, Any], force: bool = False) -> None:
    """Refuse to overwrite a stage output built from different settings.

    A data version (data/processed/<name>/<version>/) must mean one thing forever: models,
    lineage records and results refer to it by that path. To change how data is built, bump
    data.version (or pass force=true to rebuild in place on purpose)."""
    path = Path(directory) / "manifest.json"
    if force or not path.exists():
        return
    old = json.loads(path.read_text())
    changed = [k for k, v in expected.items() if k in old and _jsonable(old[k]) != _jsonable(v)]
    if changed:
        raise SystemExit(
            f"{directory} was built with different settings ({', '.join(changed)}).\n"
            "Bump data.version in your config (e.g. data.version=v2-myexperiment) to create a "
            "new data version, or add force=true to rebuild this one in place."
        )


def read_manifest(directory: Path) -> dict[str, Any]:
    path = Path(directory) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the preprocessing stage that creates it")
    return json.loads(path.read_text())
