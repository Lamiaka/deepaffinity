"""Data-version guard, da-new scaffolding and da-archive."""

import json
from pathlib import Path

import pytest

from deepaffinity import experiment
from deepaffinity.config import load_config
from deepaffinity.preprocess import common
from deepaffinity.preprocess import train as prep_train

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp, *extra):
    return load_config(
        ROOT / "configs/smoke.yaml",
        [f"data.root={tmp}/data", "force=false", *extra],
    )


def test_preprocessing_refuses_to_overwrite_a_version_with_other_settings(tmp_path):
    common.run(_cfg(tmp_path))
    common.run(_cfg(tmp_path))  # same settings: rebuilding is fine
    with pytest.raises(SystemExit, match="data.version"):
        common.run(_cfg(tmp_path, "data.min_purchases=4"))
    common.run(_cfg(tmp_path, "data.min_purchases=4", "data.version=v2"))  # new version: ok
    common.run(_cfg(tmp_path, "data.min_purchases=4", "force=true"))  # explicit: ok


def test_training_shards_guard(tmp_path):
    common.run(_cfg(tmp_path))
    prep_train.run(_cfg(tmp_path))
    with pytest.raises(SystemExit, match="policy"):
        prep_train.run(_cfg(tmp_path, "preprocess.train_policy.horizon_hours=48"))
    with pytest.raises(SystemExit, match="text_format"):
        prep_train.run(_cfg(tmp_path, "model.max_length=128"))


def test_da_new_creates_config_page_and_index_row(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/parent.yaml").write_text("base: base.yaml\nrun_name: parent\n")
    (tmp_path / "labbook").mkdir()
    (tmp_path / "labbook/007-x.md").write_text("# 007")
    (tmp_path / "labbook/README.md").write_text("| # | Experiment |\n|---|---|\n\n## Next steps\n")
    experiment.new(
        [
            "exp-a",
            "--from",
            "configs/parent.yaml",
            "--data-version",
            "v9",
            "--question",
            "does it help?",
        ]
    )
    cfg = (tmp_path / "configs/exp-a.yaml").read_text()
    assert "base: parent.yaml" in cfg and "run_name: exp-a" in cfg and "version: v9" in cfg
    page = (tmp_path / "labbook/008-exp-a.md").read_text()
    assert "does it help?" in page and "make preprocess CONFIG=configs/exp-a.yaml" in page
    index = (tmp_path / "labbook/README.md").read_text()
    assert "| 008 | exp-a | to run |" in index
    assert index.index("| 008 |") < index.index("## Next steps")  # row stays in the table
    with pytest.raises(SystemExit):
        experiment.new(["exp-a", "--from", "configs/parent.yaml"])


def test_da_archive_collects_the_run(tmp_path):
    cfg = _cfg(
        tmp_path,
        "run_name=arch",
        f"eval.output_dir={tmp_path}/ev",
        f"train.output_dir={tmp_path}/ck",
        f"gate.output_dir={tmp_path}/gt",
    )
    common.run(cfg)
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev/results.json").write_text('{"p": {}}')
    (tmp_path / "ck/final").mkdir(parents=True)
    (tmp_path / "ck/final/lineage.json").write_text(json.dumps({"git": {"sha": "abc"}}))
    out = experiment.archive(cfg, dest=tmp_path / "res")
    assert (out / "results.json").exists() and (out / "manifests/common.json").exists()
    assert json.loads((out / "summary.json").read_text())["git_sha"] == "abc"


def test_lineage_reads_hashes_from_manifests_instead_of_rehashing(tmp_path, monkeypatch):
    from deepaffinity.lineage import data_lineage
    from deepaffinity.preprocess import manifest as man
    from deepaffinity.preprocess.layout import Layout

    cfg = _cfg(tmp_path)
    common.run(cfg)
    prep_train.run(cfg)
    layout = Layout.from_cfg(cfg)
    recorded = json.loads((layout.common / "manifest.json").read_text())["files"]
    assert set(recorded) == {"events.parquet"}

    calls = []
    real = man.file_sha256
    monkeypatch.setattr(man, "file_sha256", lambda p: calls.append(p) or real(p))
    lin = data_lineage(layout, ["common", "train"])
    assert calls == []  # nothing re-read
    assert (
        lin["common"]["files"]["events.parquet"]["sha256"] == recorded["events.parquet"]["sha256"]
    )
    assert "files" not in lin["common"]["manifest"]

    # legacy manifest without hashes: hashed once, then written back
    m = json.loads((layout.train / "manifest.json").read_text())
    del m["files"]
    (layout.train / "manifest.json").write_text(json.dumps(m))
    data_lineage(layout, ["train"])
    assert len(calls) == 2  # shards.parquet + labels.json
    data_lineage(layout, ["train"])
    assert len(calls) == 2

    # a file changed after preprocessing: detected and re-hashed
    with open(layout.labels, "a") as f:
        f.write(" ")
    data_lineage(layout, ["train"])
    assert len(calls) == 3
