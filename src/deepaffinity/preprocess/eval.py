"""Evaluation preprocessing.  (da-preprocess-eval)

Evaluation users and their history cutoffs are drawn ONCE (eval/users.parquet: user_id,
cutoff_ts) according to data.split (see split.py):
  temporal       every eligible user, cutoff = data.split_ts
  random_cutoff  held-out users only (never trained on), each with a seeded random cutoff
  preprocess.eval_set=<name>  a FROZEN set of users and cutoffs (eval_set.py, da-eval-set),
               shared by every data version with the same split; written to eval/set-<name>/
Every target policy in the grid is then applied to those same users and cutoffs, so results
across policies compare the same population. Gold values go through the frozen TRAINING
vocabulary; values outside it become "<unk>" (kept, and reported separately by metrics).
Output is tokenizer-agnostic, so every model and baseline is scored on identical rows.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from ..config import load_config
from ..features import UNK, LabelSpace
from . import eval_set
from .common import load_histories
from .layout import Layout
from .manifest import read_manifest, warn, write_manifest
from .split import SplitSpec
from .targets import TargetPolicy, evaluation_targets

EXAMPLE_COLUMNS = ["user_id", "aspect", "category", "gold", "target_ts", "cutoff_ts"]


def run(cfg) -> dict[str, dict]:
    layout = Layout.from_cfg(cfg)
    common = read_manifest(layout.common)
    train = read_manifest(layout.train)
    split = SplitSpec.from_cfg(cfg)
    if train["split"] != split.to_dict() or common["split"] != split.to_dict():
        raise ValueError("data.split differs from the one used in earlier stages")
    labels = LabelSpace.load(layout.labels)
    histories = load_histories(layout.events)
    data_end = common["stats"]["ts_max"]

    frozen = None
    if layout.eval_set:
        cutoffs, meta = eval_set.load(cfg, layout.eval_set, split)
        present = cutoffs.user_id.isin(histories.keys())
        frozen = {
            "name": layout.eval_set,
            "sha256": meta["sha256"],
            "users": len(cutoffs),
            "users_missing_in_data": int((~present).sum()),
        }
        if not present.all():
            warn(f"{frozen['users_missing_in_data']} eval-set users are not in this data version")
        cutoffs = cutoffs[present].reset_index(drop=True)
    else:
        cutoffs = split.eval_cutoffs(histories, cfg.preprocess.get("eval_max_users"))
    if split.mode != "temporal":
        trained = set(split.train_users(histories))
        assert not trained & set(cutoffs.user_id), "evaluation user also used for training"
    if cutoffs.empty:
        warn(
            "no evaluation users: nobody has history before a cutoff and a purchase after it. "
            "Check data.split."
        )
    eval_root = layout.eval_root
    eval_root.mkdir(parents=True, exist_ok=True)
    cutoffs.to_parquet(eval_root / "users.parquet", index=False)
    users_info = {"users": len(cutoffs), "split": split.to_dict()}
    if frozen:
        users_info["eval_set"] = frozen
    write_manifest(eval_root, "eval_users", users_info, files=["users.parquet"])

    out = {}
    for pcfg in cfg.preprocess.eval_policies:
        policy = TargetPolicy.from_cfg(pcfg)
        rows, n_unk = [], 0
        for uid, cutoff in zip(cutoffs.user_id, cutoffs.cutoff_ts, strict=True):
            for t in evaluation_targets(histories[uid], labels.aspect_names, policy, int(cutoff)):
                gold = labels.aspects[t.aspect].canonical(t.value)
                n_unk += gold == UNK
                rows.append((uid, t.aspect, t.category, gold, t.ts, int(cutoff)))
        df = pd.DataFrame(rows, columns=EXAMPLE_COLUMNS)
        d = layout.eval_dir(policy.name)
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "examples.parquet", index=False)
        n_users = len(cutoffs)
        late = 0
        if policy.window_s is not None and data_end:
            late = int((cutoffs.cutoff_ts + policy.horizon_s + policy.window_s > data_end).sum())
        stats = {
            "examples": len(df),
            "users_with_target": int(df.user_id.nunique()),
            "user_coverage": df.user_id.nunique() / n_users if n_users else 0.0,
            "gold_unk": n_unk,
            "gold_unk_rate": n_unk / len(df) if len(df) else 0.0,
            "per_aspect": df.aspect.value_counts().to_dict(),
            "users_window_past_data_end": late,
        }
        write_manifest(
            d,
            "eval",
            {
                "policy": policy.__dict__,
                "split": split.to_dict(),
                "labels_from": str(layout.labels),
                "train_created": train["created"],
                "stats": stats,
            },
            files=["examples.parquet"],
        )
        if n_users and not len(df):
            warn(f"eval policy {policy.name}: 0 examples (window may be too short for this data)")
        out[policy.name] = stats
    return out


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(json.dumps(run(load_config(argv[0], argv[1:])), indent=1))


if __name__ == "__main__":
    main()
