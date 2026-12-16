"""Frozen evaluation sets: the same users and cutoffs for every data version.  (da-eval-set)

    da-eval-set <config> [name=fixed20k] [max_users=20000] [force=true]

Why: da-preprocess-eval draws its users with random.sample over the list of eligible held-out
users. That picks list positions, so a data version with a few events more or less (e.g. a
different loader) ends up with a mostly different sample, and two versions cannot be compared
on the same users. A frozen set is drawn once and then reused by every data version with the
same data.split, through `preprocess.eval_set: <name>`.

How (random_cutoff mode only), from the config's common/events.parquet:
  1. every held-out user (SplitSpec.is_eval_user) with an eligible cutoff gets the usual
     seeded per-user cutoff (SplitSpec.user_cutoff, identical to da-preprocess-eval's), so
     users shared with older eval sets keep their cutoffs;
  2. the max_users users with the smallest SplitSpec.eval_set_key (sha256 of seed and user id)
     are kept. Who is in depends only on each user's own id.

Writes <preprocess.eval_sets_dir>/<name>.parquet (user_id, cutoff_ts; default dir
data/eval_sets, committed to git) and <name>.json (provenance and the file's sha256). A set is
never rebuilt in place (force=true overrides): results refer to it by name.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..gitinfo import git_sha
from .common import load_histories
from .layout import Layout
from .manifest import file_sha256
from .split import RANDOM_CUTOFF, SplitSpec

COLUMNS = ["user_id", "cutoff_ts"]


def sets_dir(cfg) -> Path:
    pre = cfg.get("preprocess") or {}
    return Path(pre.get("eval_sets_dir") or "data/eval_sets")


def select(histories: dict, split: SplitSpec, max_users: int | None) -> tuple[pd.DataFrame, int]:
    """(user_id, cutoff_ts) sorted by user, and the number of eligible held-out users."""
    if split.mode != RANDOM_CUTOFF:
        raise ValueError("frozen eval sets need data.split.mode=random_cutoff")
    rows = []
    for u in sorted(histories):
        if split.is_eval_user(u):
            cutoff = split.user_cutoff(u, histories[u])
            if cutoff is not None:
                rows.append((u, int(cutoff)))
    eligible = len(rows)
    if max_users and eligible > max_users:
        rows = sorted(sorted(rows, key=lambda r: split.eval_set_key(r[0]))[:max_users])
    return pd.DataFrame(rows, columns=COLUMNS), eligible


def build(cfg, name: str, max_users: int | None, force: bool = False) -> dict:
    split = SplitSpec.from_cfg(cfg)
    out = sets_dir(cfg) / f"{name}.parquet"
    if out.exists() and not force:
        raise SystemExit(
            f"{out} exists. An eval set is frozen once built; pick another name "
            "(or force=true to rebuild it on purpose)."
        )
    layout = Layout.from_cfg(cfg)
    df, eligible = select(load_histories(layout.events), split, max_users)
    if df.empty:
        raise SystemExit("no eligible held-out users: check data.split and the events file")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    meta = {
        "name": name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_sha(),
        "split": split.to_dict(),
        "max_users": max_users,
        "eligible_users": eligible,
        "users": len(df),
        "cutoff_range": [int(df.cutoff_ts.min()), int(df.cutoff_ts.max())],
        "drawn_from": {
            "events": str(layout.events),
            "events_sha256": file_sha256(layout.events),
        },
        "selection": "held-out users with an eligible cutoff; smallest sha256(seed:evalset:user)",
        "sha256": file_sha256(out),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def load(cfg, name: str, split: SplitSpec) -> tuple[pd.DataFrame, dict]:
    """The frozen set, checked: same split, unchanged file, only held-out users."""
    path = sets_dir(cfg) / f"{name}.parquet"
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"{path} (+ .json) missing: run `da-eval-set <config> name={name}`")
    meta = json.loads(meta_path.read_text())
    if meta["split"] != split.to_dict():
        raise ValueError(
            f"eval set {name} was drawn under data.split {meta['split']}, "
            f"this config has {split.to_dict()}"
        )
    if file_sha256(path) != meta["sha256"]:
        raise ValueError(f"{path} changed since it was built (sha256 differs from {meta_path})")
    df = pd.read_parquet(path)
    leaked = [u for u in df.user_id if not split.is_eval_user(u)]
    if leaked:
        raise ValueError(f"eval set {name} holds {len(leaked)} training users, e.g. {leaked[:3]}")
    return df, meta


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    name = str(cfg.get("name") or "fixed20k")
    max_users = cfg.get("max_users", 20000)
    meta = build(cfg, name, int(max_users) if max_users else None, bool(cfg.get("force")))
    print(json.dumps(meta, indent=1))
    print(
        f"-> {sets_dir(cfg) / name}.parquet. Use it with preprocess.eval_set={name}, then "
        "da-preprocess-eval (results go to eval/set-<name>/)."
    )


if __name__ == "__main__":
    main()
