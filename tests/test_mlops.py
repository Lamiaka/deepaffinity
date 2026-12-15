"""Lineage, model registry, champion/challenger gate, model card and the HTTP server,
end to end on the synthetic smoke data with a throwaway sqlite MLflow store."""

import json
import os
from pathlib import Path

import pytest

from deepaffinity.config import load_config
from deepaffinity.lineage import eval_set_id, file_sha256, read_bundle_lineage
from deepaffinity.preprocess import common
from deepaffinity.preprocess import eval as prep_eval
from deepaffinity.preprocess import train as prep_train
from deepaffinity.preprocess.layout import Layout
from deepaffinity.training.train import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mlops")
    old = os.getcwd()
    os.chdir(tmp)  # mlflow writes ./mlruns; bundle paths are recorded relative to cwd
    sandbox = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"  # own registry: versions 1, 2

    def cfg_for(run: str, *extra: str):
        return load_config(
            ROOT / "configs/smoke.yaml",
            [
                "data.root=data",
                f"run_name={run}",
                f"train.output_dir=ckpt/{run}",
                f"eval.output_dir=eval/{run}",
                "registry.enabled=true",
                f"gate.output_dir=gate/{run}",
                *extra,
            ],
        )

    cfg = cfg_for("a")
    for stage in (common, prep_train, prep_eval):
        stage.run(cfg)
    bundle_a = train(cfg)
    bundle_b = train(cfg_for("b", "seed=1", "train.max_steps=30"))
    yield cfg_for, Path(bundle_a), Path(bundle_b)
    os.chdir(old)
    os.environ["MLFLOW_TRACKING_URI"] = sandbox


def test_bundle_lineage_matches_data(env):
    cfg_for, a, _ = env
    lin = read_bundle_lineage(a)
    layout = Layout.from_cfg(cfg_for("a"))
    assert lin["data"]["train"]["files"]["shards.parquet"]["sha256"] == file_sha256(layout.shards)
    assert lin["data"]["common"]["manifest"]["stage"] == "common"
    assert lin["mlflow_run_id"] and lin["config_hash"] and lin["step"] == 60
    assert lin["registry"] == {"name": "deepaffinity-synthetic", "version": "1"}
    assert "run_name: a" in (a / "config.yaml").read_text()
    assert not Path(lin["data"]["root"]).is_absolute()


def test_registry_version_points_back_to_run_and_data(env):
    cfg_for, a, _ = env
    from deepaffinity import registry

    cfg = cfg_for("a")
    mv = registry.client(cfg).get_model_version("deepaffinity-synthetic", "1")
    lin = read_bundle_lineage(a)
    assert mv.run_id == lin["mlflow_run_id"]
    assert mv.tags == {}  # lineage is on the run, not copied; gate/hub add their own tags
    assert (
        Path(registry.bundle_for_version(mv), "heads.pt").read_bytes()
        == (a / "heads.pt").read_bytes()
    )  # the version carries the full bundle
    run = registry.client(cfg).get_run(mv.run_id)
    assert run.data.tags["registry.version"] == "1"
    assert run.data.tags["stage"] == "train"
    assert run.data.tags["config_hash"] == lin["config_hash"]
    assert run.data.tags["git_sha"] == lin["git"]["sha"]
    assert (
        run.data.tags["data.train.shards.parquet.sha256"]
        == lin["data"]["train"]["files"]["shards.parquet"]["sha256"][:16]
    )


def test_gate_promotes_then_rejects(env):
    cfg_for, a, b = env
    from deepaffinity import registry
    from deepaffinity.evaluation.gate import gate

    first = gate(cfg_for("a"), str(a))  # no champion yet
    assert first["decision"] == "promote" and first["alias"] == "champion"
    assert str(registry.version_by_alias(cfg_for("a"), "champion").version) == "1"

    rej = gate(cfg_for("b", "gate.min_delta=1.0"), str(b))  # impossible bar
    assert rej["decision"] == "reject" and rej["alias"] == "challenger"
    assert rej["champion"]["registry"]["version"] == "1"
    assert rej["eval_set_id"] == first["eval_set_id"]  # same eval set, comparable
    # paired bootstrap on the same rows reproduces the gate's own delta
    assert first["bootstrap"] is None  # nothing to compare with
    boot = rej["bootstrap"]
    assert boot["delta"] == pytest.approx(rej["candidate"]["score"] - rej["champion"]["score"])
    assert boot["ci95_low"] <= boot["ci95_high"]
    assert json.loads(Path("gate/b/gate_report.json").read_text())["decision"] == "reject"

    ok = gate(cfg_for("b", "gate.min_delta=-1.0"), str(b))
    assert ok["decision"] == "promote"
    assert str(registry.version_by_alias(cfg_for("b"), "champion").version) == "2"
    mv = registry.client(cfg_for("b")).get_model_version("deepaffinity-synthetic", "2")
    assert mv.tags["gate.decision"] == "promote" and mv.tags["gate.vs_version"] == "1"
    assert "champion" in mv.aliases


def test_runs_record_datasets_and_models(env):
    """Training run: Datasets = the shards it trained on. Gate run: eval sets + both models."""
    cfg_for, a, _ = env
    from deepaffinity import registry

    c = registry.client(cfg_for("a"))
    lin = read_bundle_lineage(a)
    train_run = c.get_run(lin["mlflow_run_id"])
    (ds,) = train_run.inputs.dataset_inputs
    assert ds.dataset.name == "synthetic/v1/train"
    sha = lin["data"]["train"]["files"]["shards.parquet"]["sha256"]
    assert ds.dataset.digest == sha[:16]
    assert {t.key: t.value for t in ds.tags}["mlflow.data.context"] == "training"

    gate_runs = c.search_runs(
        [train_run.info.experiment_id],
        "tags.stage = 'gate'",
        order_by=["attributes.start_time DESC"],
    )
    run = c.get_run(gate_runs[0].info.run_id)  # search_runs leaves model inputs out
    names = {d.dataset.name for d in run.inputs.dataset_inputs}
    assert names and all(n.startswith("synthetic/v1/eval/") for n in names)
    model_ids = {m.model_id for m in run.inputs.model_inputs}  # from metrics logged per model
    assert (
        registry.model_id(cfg_for("a"), {"name": "deepaffinity-synthetic", "version": "1"})
        in model_ids
    )


def test_eval_set_id_changes_with_examples():
    d = {"eval": {"files": {"users.parquet": {"sha256": "u"}}, "policies": {}}}
    base = eval_set_id(d)
    d["eval"]["policies"]["p"] = {"files": {"examples.parquet": {"sha256": "x"}}}
    assert eval_set_id(d) != base


def test_model_card_has_lineage(env):
    _, a, _ = env
    from deepaffinity.modelcard import render

    card = render(a, "me/deepaffinity-test")
    lin = read_bundle_lineage(a)
    assert lin["config_hash"] in card and "deepaffinity-synthetic v1" in card


def test_registered_model_serves_like_the_predictor(env):
    """models:/<name>/1 through plain MLflow == Predictor on the checkpoint (train/serve)."""
    import mlflow

    from deepaffinity.inference import Predictor

    _, a, _ = env
    model = mlflow.pyfunc.load_model("models:/deepaffinity-synthetic/1")
    history = [
        {
            "ts": 1600000000,
            "text": "running shoe",
            "category": "shoes",
            "aspects": {"brand": "nike", "size": "9"},
        },
        {"ts": 1600100000, "text": "t-shirt", "category": "tops", "aspects": {"size": "m"}},
    ]
    out = model.predict([{"history": history, "category": "shoes", "top_k": 3}])[0]
    assert set(out["predictions"]) == {"brand", "size", "color"}
    assert len(out["predictions"]["size"]) == 3
    assert out["predictions"]["size"][0]["value"] != "<unk>"
    ref = Predictor.from_bundle(str(a)).predict_proba(history, "shoes", None, 3, False)
    assert [v for v, _ in ref["size"]] == [p["value"] for p in out["predictions"]["size"]]

    emb = model.predict([{"history": history, "output": "embedding"}])[0]["embedding"]
    assert len(emb) == 64


def test_gate_reuses_evaluate_results_for_the_same_model_and_eval_set(env, monkeypatch):
    cfg_for, a, b = env
    from deepaffinity.evaluation import evaluate as ev_mod
    from deepaffinity.evaluation import gate as gate_mod

    cfg = cfg_for("b", "gate.min_delta=1.0")
    ev_mod.main([str(ROOT / "configs/smoke.yaml"), *_overrides(cfg), f"checkpoint={b}"])
    calls = []
    real = gate_mod.evaluate
    monkeypatch.setattr(
        gate_mod,
        "evaluate",
        lambda c, ck, baselines=True, predictions=None: (
            calls.append(ck) or real(c, ck, baselines, predictions)
        ),
    )
    rep = gate_mod.gate(cfg, str(b), champion=str(a))
    assert calls == [str(a)]  # only the champion was scored
    assert rep["bootstrap"] is not None  # candidate rows came from eval/b/predictions.parquet
    assert rep["candidate"]["results_from"].startswith("eval/b/results.json")

    calls.clear()
    rep = gate_mod.gate(cfg, str(a), champion=str(b))  # different model: cache must not match
    assert calls == [str(a), str(b)]
    assert rep["candidate"]["results_from"] == "scored by this gate"


def _overrides(cfg):
    from omegaconf import OmegaConf

    keep = [
        "data.root",
        "run_name",
        "train.output_dir",
        "eval.output_dir",
        "registry.enabled",
        "gate.output_dir",
    ]
    return [f"{k}={OmegaConf.select(cfg, k)}" for k in keep]
