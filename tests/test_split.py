"""Random-cutoff split: user disjointness, determinism, cutoff validity, <unk> handling."""

from pathlib import Path

import pandas as pd
import pytest
from helpers import purchase as p
from omegaconf import OmegaConf

from deepaffinity.config import load_config
from deepaffinity.evaluation.evaluate import evaluate
from deepaffinity.evaluation.metrics import report
from deepaffinity.features import UNK, Vocab
from deepaffinity.preprocess import common
from deepaffinity.preprocess import eval as prep_eval
from deepaffinity.preprocess import train as prep_train
from deepaffinity.preprocess.common import load_histories
from deepaffinity.preprocess.layout import Layout
from deepaffinity.preprocess.split import SplitSpec
from deepaffinity.training.train import train

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400


def spec(**kw):
    return SplitSpec(mode="random_cutoff", eval_user_frac=0.3, seed=1, **kw)


def test_user_roles_are_deterministic_and_disjoint():
    users = [f"u{i}" for i in range(1000)]
    s = spec()
    train = set(s.train_users(users))
    held = {u for u in users if s.is_eval_user(u)}
    assert not train & held and train | held == set(users)
    assert 0.25 < len(held) / len(users) < 0.35
    assert held == {u for u in reversed(users) if spec().is_eval_user(u)}


def test_candidate_cutoffs_have_history_and_a_later_purchase():
    events = [p(0, size="s"), p(5 * DAY, size="m"), p(9 * DAY, size="l")]
    assert spec().candidate_cutoffs(events) == [5 * DAY, 9 * DAY]
    assert spec(max_cutoff_ts=6 * DAY).candidate_cutoffs(events) == [9 * DAY]
    assert spec().candidate_cutoffs([p(0)]) == []


def test_eval_cutoffs_are_reproducible():
    hist = {f"u{i}": [p(d * DAY, size="m") for d in range(0, 50, 5)] for i in range(200)}
    a, b = spec().eval_cutoffs(hist, None), spec().eval_cutoffs(hist, None)
    assert a.equals(b) and len(a) > 0
    assert a.cutoff_ts.nunique() > 1  # cutoffs genuinely vary per user


def test_unk_vocab_and_metrics():
    v = Vocab([UNK, "red", "blue"])
    assert v.encode("Green") == v.unk_id and v.canonical("Green") == UNK
    assert "red" in v and UNK not in v and v.encode(None) < 0
    m = report({"color": (["red", UNK, "blue"], ["red", "blue", UNK])})
    # gold <unk> excluded from main F1; predicting <unk> is an abstention
    assert m["color/n"] == 2 and m["color/recall"] == 0.5 and m["color/precision"] == 1.0
    assert abs(m["color/gold_unk_rate"] - 1 / 3) < 1e-9


@pytest.fixture(scope="module")
def random_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rc")
    cfg = load_config(
        ROOT / "configs/smoke.yaml",
        [
            f"data.root={tmp}/data",
            f"train.output_dir={tmp}/ckpt",
            "data.split.mode=random_cutoff",
            "data.split.eval_user_frac=0.3",
            "preprocess.eval_policies=[{name: h24h_any, horizon_hours: 24, window_days: null}]",
        ],
    )
    common.run(cfg)
    prep_train.run(cfg)
    prep_eval.run(cfg)
    return cfg


def test_random_mode_keeps_eval_users_out_of_training(random_run):
    layout = Layout.from_cfg(random_run)
    shards = set(pd.read_parquet(layout.shards).user_id)
    cut = pd.read_parquet(layout.eval_dir("_").parent / "users.parquet")
    assert len(cut) > 0 and not shards & set(cut.user_id)
    assert cut.cutoff_ts.nunique() > 1


def test_random_mode_history_strictly_before_each_cutoff(random_run):
    layout = Layout.from_cfg(random_run)
    hist = load_histories(layout.events)
    ex = pd.read_parquet(layout.eval_dir("h24h_any") / "examples.parquet")
    assert len(ex) > 0
    for r in ex.itertuples():
        assert r.target_ts >= r.cutoff_ts
        assert any(e.ts < r.cutoff_ts for e in hist[r.user_id])


def test_random_mode_trains_and_evaluates(random_run):
    cfg = OmegaConf.merge(random_run, {"train": {"max_steps": 5}})
    bundle = train(cfg)
    res = evaluate(cfg, str(bundle))
    assert set(res["h24h_any"]) == {"MCV", "PMCV", "MRV", "DeepAffinity", "DeepAffinity-abstain"}


def test_split_change_is_detected(random_run):
    bad = OmegaConf.merge(random_run, {"data": {"split": {"eval_user_frac": 0.5}}})
    with pytest.raises(ValueError, match="data.split"):
        prep_train.run(bad)


def test_frozen_eval_set_replaces_the_sample(random_run, tmp_path):
    from deepaffinity.preprocess import eval_set

    cfg = OmegaConf.merge(
        random_run, {"preprocess": {"eval_set": "frz", "eval_sets_dir": str(tmp_path)}}
    )
    eval_set.build(cfg, "frz", 5)
    sampled = Layout.from_cfg(random_run)
    before = pd.read_parquet(sampled.eval_root / "users.parquet")
    prep_eval.run(cfg)
    layout = Layout.from_cfg(cfg)
    assert layout.eval_root == sampled.eval_root / "set-frz"
    frozen = pd.read_parquet(tmp_path / "frz.parquet")
    assert pd.read_parquet(layout.eval_root / "users.parquet").equals(frozen)
    # the version's own sampled eval set is left as it was
    assert pd.read_parquet(sampled.eval_root / "users.parquet").equals(before)
    assert (layout.eval_dir("h24h_any") / "examples.parquet").exists()
