"""End to end on synthetic data, stage by stage, plus train/serve consistency checks."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from deepaffinity.config import load_config
from deepaffinity.evaluation.evaluate import evaluate
from deepaffinity.features import clean_event, encode_history
from deepaffinity.inference import Predictor
from deepaffinity.inference.embed import run as embed
from deepaffinity.preprocess import common
from deepaffinity.preprocess import eval as prep_eval
from deepaffinity.preprocess import train as prep_train
from deepaffinity.preprocess.common import load_histories
from deepaffinity.preprocess.layout import Layout
from deepaffinity.training.train import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    cfg = load_config(
        ROOT / "configs/smoke.yaml",
        [f"data.root={tmp}/data", f"train.output_dir={tmp}/ckpt", f"eval.output_dir={tmp}/eval"],
    )
    stats = {
        "common": common.run(cfg),
        "train": prep_train.run(cfg),
        "eval": prep_eval.run(cfg),
    }
    bundle = train(cfg)
    return cfg, stats, bundle


def test_preprocessing_stats(run):
    cfg, stats, _ = run
    assert stats["common"]["users"] > 50
    assert stats["common"]["aspect_coverage"] == {"brand": 1.0, "size": 1.0, "color": 1.0}
    assert stats["train"]["users"] > 0 and stats["train"]["unk_rate"] < 0.5
    assert set(stats["eval"]) == {"h24h_w7d", "h7d_w14d", "h24h_w7d_all"}
    assert stats["eval"]["h24h_w7d_all"]["examples"] >= stats["eval"]["h24h_w7d"]["examples"]


def test_no_test_period_in_training_shards(run):
    cfg, _, _ = run
    layout = Layout.from_cfg(cfg)
    split = int(cfg.data.split_ts)
    shards = pd.read_parquet(layout.shards)
    hist = load_histories(layout.events)
    for r in shards.head(20).itertuples():
        n_pre = sum(e.ts < split for e in hist[r.user_id])
        assert len(r.cls_positions) <= n_pre


def test_train_and_serve_encode_identically(run):
    """The shard for a user equals what the Predictor builds from the same raw history."""
    cfg, _, bundle = run
    layout = Layout.from_cfg(cfg)
    pred = Predictor.from_bundle(str(bundle))
    split = int(cfg.data.split_ts)
    hist = load_histories(layout.events)
    shards = pd.read_parquet(layout.shards).set_index("user_id")
    for uid in list(shards.index[:10]):
        raw = [e.to_record() for e in hist[uid] if e.ts < split]  # as a UI would send it
        enc = encode_history(pred.prepare(raw), pred.tok, pred.fmt)
        assert enc.input_ids == list(shards.loc[uid, "input_ids"])
        assert enc.cls_positions == list(shards.loc[uid, "cls_positions"])


def test_common_events_are_already_clean(run):
    cfg, _, _ = run
    hist = load_histories(Layout.from_cfg(cfg).events)
    events = next(iter(hist.values()))
    assert all(clean_event(e, list(cfg.data.aspects)) == e for e in events)


def test_evaluation_grid(run):
    cfg, _, bundle = run
    rows: list[dict] = []
    res = evaluate(cfg, str(bundle), predictions=rows)
    assert set(res) == {"h24h_w7d", "h7d_w14d", "h24h_w7d_all"}
    # saved predictions reproduce the reported numbers (recall on gold values in the vocab)
    df = pd.DataFrame(rows)
    one = df[(df.policy == "h24h_w7d") & (df.model == "MCV") & (df.aspect == "size")]
    known = one[one.gold != "<unk>"]
    assert len(known) == res["h24h_w7d"]["MCV"]["size/n"]
    assert (known.pred == known.gold).mean() == pytest.approx(res["h24h_w7d"]["MCV"]["size/recall"])
    for per_model in res.values():
        assert set(per_model) == {"MCV", "PMCV", "MRV", "DeepAffinity", "DeepAffinity-abstain"}
        assert all(0 <= m["mean/f1"] <= 1 for m in per_model.values())
    # synthetic users have strong personal preferences, so PMCV must beat MCV
    assert res["h24h_w7d"]["PMCV"]["mean/f1"] > res["h24h_w7d"]["MCV"]["mean/f1"]


def test_predictor_api_and_embeddings(run):
    cfg, _, bundle = run
    pred = Predictor.from_bundle(str(bundle))
    hist = [
        {
            "ts": 1,
            "event_type": "purchase",
            "text": "acme top",
            "category": "Clothing",
            "aspects": {"Brand": "ACME", "size": "M"},
        }
    ]
    probs = pred.predict_proba(hist, "Shoes > Women > Sneakers", top_k=100)
    assert set(probs) == {"brand", "size", "color"}
    assert abs(sum(p for _, p in probs["size"]) - 1) < 1e-4
    known = pred.predict_proba(hist, "Shoes > Women > Sneakers", top_k=100, allow_unk=False)
    assert all(v != "<unk>" for a in known for v, _ in known[a])
    queries = [(a, "Shoes > Women > Sneakers") for a in ("brand", "size", "color")]
    assert "<unk>" not in pred.predict_many(hist, queries)
    out = embed(
        load_config(
            ROOT / "configs/smoke.yaml",
            [
                f"data.root={cfg.data.root}",
                f"checkpoint={bundle}",
                f"embed.output_dir={Path(cfg.data.root).parent}/embed",
            ],
        )
    )
    emb = pd.read_parquet(out)
    assert len(emb) > 0 and len(emb.embedding.iloc[0]) == 64


def test_training_refuses_mismatched_shards(run):
    cfg, _, _ = run
    bad = load_config(
        ROOT / "configs/smoke.yaml", [f"data.root={cfg.data.root}", "model.structured=false"]
    )
    with pytest.raises(ValueError, match="text format"):
        train(bad)


def test_manifests_written(run):
    cfg, _, _ = run
    layout = Layout.from_cfg(cfg)
    for d in [layout.common, layout.train, layout.eval_dir("h24h_w7d")]:
        assert json.loads((d / "manifest.json").read_text())["stage"]


def test_all_policies_use_the_same_eval_users(run):
    cfg, stats, _ = run
    layout = Layout.from_cfg(cfg)
    users = set(pd.read_parquet(layout.eval_dir("_").parent / "users.parquet").user_id)
    assert 0 < len(users) <= cfg.preprocess.eval_max_users
    for name in stats["eval"]:
        ex = pd.read_parquet(layout.eval_dir(name) / "examples.parquet")
        assert set(ex.user_id) <= users
    # the same users and history cutoff: "all" only adds targets, never new users
    first = set(pd.read_parquet(layout.eval_dir("h24h_w7d") / "examples.parquet").user_id)
    allp = set(pd.read_parquet(layout.eval_dir("h24h_w7d_all") / "examples.parquet").user_id)
    assert first == allp


def test_batched_embeddings_match_single_passes(run):
    _, _, bundle = run
    cfg = run[0]
    pred = Predictor.from_bundle(str(bundle))
    hist = load_histories(Layout.from_cfg(cfg).events)
    users = sorted(hist)[:12]
    histories = [hist[u][: 2 + i % 7] for i, u in enumerate(users)]  # varied lengths -> padding
    batched = pred.affinity_embeddings(histories, batch_size=5)
    for h, b in zip(histories, batched, strict=True):
        assert torch.allclose(pred.affinity_embedding(h), b, atol=1e-4)
