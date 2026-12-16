"""Frozen eval sets (da-eval-set): stable membership, same cutoffs, checked loading."""

import json

import pandas as pd
import pytest
from helpers import purchase as p
from omegaconf import OmegaConf

from deepaffinity.preprocess import eval_set
from deepaffinity.preprocess.split import SplitSpec

DAY = 86400
SPLIT = SplitSpec(mode="random_cutoff", eval_user_frac=0.5, seed=3)


def histories(n, start=0):
    return {f"u{i}": [p(d * DAY, size="m") for d in range(0, 40, 4)] for i in range(start, n)}


def test_membership_depends_only_on_the_users_own_id():
    h = histories(400)
    base, eligible = eval_set.select(h, SPLIT, 50)
    assert len(base) == 50 and eligible > 50
    # removing users that are not in the set changes nothing
    outside = [u for u in h if u not in set(base.user_id)][:100]
    fewer = {u: e for u, e in h.items() if u not in outside}
    assert eval_set.select(fewer, SPLIT, 50)[0].equals(base)
    # one new user can displace at most one member (random.sample would reshuffle most)
    more = {**h, **histories(401, 400)}
    assert len(set(eval_set.select(more, SPLIT, 50)[0].user_id) ^ set(base.user_id)) <= 2


def test_cutoffs_match_the_sampled_eval_stage():
    h = histories(200)
    frozen, _ = eval_set.select(h, SPLIT, None)
    sampled = SPLIT.eval_cutoffs(h, None)
    assert frozen.equals(sampled)  # no cap: same users, same seeded cutoffs
    assert all(SPLIT.is_eval_user(u) for u in frozen.user_id)


def test_build_and_load_are_checked(tmp_path):
    root = tmp_path / "data"
    events = root / "toy" / "v1" / "common"
    events.mkdir(parents=True)
    rows = [
        (u, e.ts, e.event_type, e.text, e.category, json.dumps(e.aspects))
        for u, evs in histories(300).items()
        for e in evs
    ]
    pd.DataFrame(
        rows, columns=["user_id", "ts", "event_type", "text", "category", "aspects"]
    ).to_parquet(events / "events.parquet")
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "root": str(root),
                "name": "toy",
                "version": "v1",
                "split": {"mode": "random_cutoff", "eval_user_frac": 0.5, "seed": 3},
            },
            "preprocess": {"eval_sets_dir": str(tmp_path / "sets")},
        }
    )
    meta = eval_set.build(cfg, "s", 40)
    assert meta["users"] == 40 and meta["eligible_users"] > 40
    with pytest.raises(SystemExit, match="frozen"):
        eval_set.build(cfg, "s", 40)
    df, _ = eval_set.load(cfg, "s", SPLIT)
    assert len(df) == 40
    with pytest.raises(ValueError, match="data.split"):
        eval_set.load(cfg, "s", SplitSpec(mode="random_cutoff", eval_user_frac=0.2, seed=3))
    path = tmp_path / "sets" / "s.parquet"
    df.iloc[:-1].to_parquet(path)
    with pytest.raises(ValueError, match="changed"):
        eval_set.load(cfg, "s", SPLIT)
