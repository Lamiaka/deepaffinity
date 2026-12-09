"""An interrupted training run, restarted with train.resume=true, ends where an uninterrupted
run ends: same weights, same MLflow run, resume file removed."""

from pathlib import Path

import pytest
import torch

from deepaffinity.config import load_config
from deepaffinity.preprocess import common
from deepaffinity.preprocess import train as prep_train
from deepaffinity.training import train as train_mod

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp, run, *extra):
    return load_config(
        ROOT / "configs/smoke.yaml",
        [
            f"data.root={tmp}/data",
            f"run_name={run}",
            f"train.output_dir={tmp}/ck/{run}",
            "train.max_steps=40",
            "train.resume_every=20",
            "train.save_every=0",
            "train.device=cpu",
            *extra,
        ],
    )


def _interrupted(tmp, run, monkeypatch, *extra):
    """Train until the first resume file is written, then die (sleep / Ctrl+C)."""
    real = train_mod.save_resume_state

    def save_then_crash(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt

    monkeypatch.setattr(train_mod, "save_resume_state", save_then_crash)
    with pytest.raises(KeyboardInterrupt):
        train_mod.train(_cfg(tmp, run, *extra))
    monkeypatch.setattr(train_mod, "save_resume_state", real)
    return tmp / "ck" / run / "resume.pt"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume")
    cfg = _cfg(tmp, "x")
    common.run(cfg)
    prep_train.run(cfg)
    return tmp


@pytest.mark.parametrize("batching", [[], ["train.batch_tokens=512"]], ids=["rows", "tokens"])
def test_resume_reproduces_an_uninterrupted_run(data, monkeypatch, batching):
    tag = "tok" if batching else "rows"
    straight = train_mod.train(_cfg(data, f"straight-{tag}", *batching))
    state = _interrupted(data, f"resumed-{tag}", monkeypatch, *batching)
    saved = torch.load(state, weights_only=False)
    assert saved["step"] == 20

    resumed = train_mod.train(_cfg(data, f"resumed-{tag}", "train.resume=true", *batching))
    assert not state.exists()
    a = torch.load(straight / "heads.pt")["heads"]
    b = torch.load(resumed / "heads.pt")["heads"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k
    lineage = (resumed / "lineage.json").read_text()
    assert saved["run_id"] in lineage  # same MLflow run continued


def test_resume_refuses_a_different_config(data, monkeypatch):
    _interrupted(data, "changed", monkeypatch)
    with pytest.raises(SystemExit, match="different config"):
        train_mod.train(_cfg(data, "changed", "train.resume=true", "train.lr=0.1"))
