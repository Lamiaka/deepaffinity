"""Copy a job's working folder to the bucket (and back), safely and incrementally.

The job writes everything locally (fast disk; MLflow's sqlite needs real file locking) and a
background thread mirrors it to /gcs/<bucket>/runs/<run>/state every few minutes, so a
preempted Spot VM loses at most that much, and `da-cloud pull` can fetch a live snapshot.
sqlite files are copied with sqlite's online backup API (a consistent snapshot even while
MLflow writes); everything else only when size or mtime changed.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from pathlib import Path


def _sqlite_snapshot(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(src) as a, sqlite3.connect(tmp) as b:
        a.backup(b)
    a.close()
    b.close()
    shutil.copyfile(tmp, dst)  # no rename: renames are not atomic on Cloud Storage FUSE
    tmp.unlink(missing_ok=True)


def mirror(src: Path, dst: Path, skip: tuple[str, ...] = (".tmp",)) -> int:
    """Copy new or changed files from src to dst (never deletes). Returns files copied."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return 0
    n = 0
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        if f.name.endswith(skip):
            continue
        out = dst / f.relative_to(src)
        st = f.stat()
        if out.exists():
            o = out.stat()
            if o.st_size == st.st_size and o.st_mtime >= st.st_mtime:
                continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".db":
            _sqlite_snapshot(f, out)
        else:
            shutil.copyfile(f, out)
        n += 1
    return n


class PeriodicMirror:
    """Background mirror every `minutes`; call stop() for a final pass."""

    def __init__(self, src: Path, dst: Path, minutes: float) -> None:
        self.src, self.dst, self.interval = src, dst, max(1.0, minutes * 60)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                n = mirror(self.src, self.dst)
                print(f"[sync] {n} files -> {self.dst}", flush=True)
            except Exception as e:  # never kill training over a sync hiccup
                print(f"[sync] failed: {e!r}", flush=True)

    def __enter__(self) -> PeriodicMirror:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=60)
        n = mirror(self.src, self.dst)
        print(f"[sync] final: {n} files -> {self.dst}", flush=True)
