"""Score baselines and (optionally) a trained model on every evaluation set.

    da-evaluate configs/x.yaml [checkpoint=checkpoints/<run>/final]

Each eval set comes from da-preprocess-eval under one target policy, so the output is a
table of micro-F1 per model x policy (e.g. accuracy vs prediction horizon).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import mlflow
import pandas as pd
from tqdm import tqdm

from .. import registry
from ..config import load_config
from ..device import pick_device
from ..features import LabelSpace
from ..lineage import (
    build_lineage,
    config_yaml,
    file_sha256,
    read_bundle_lineage,
    summary_tags,
)
from ..modeling.bundle import resolve_bundle_path
from ..preprocess.common import load_histories
from ..preprocess.layout import Layout
from ..preprocess.manifest import read_manifest
from ..preprocess.split import SplitSpec
from ..preprocess.targets import TargetPolicy
from ..registry import rel_path
from ..tracking import log_inputs, setup_mlflow, str_tags
from .heuristics import MCV, MRV, PMCV
from .metrics import report


def _score(examples: pd.DataFrame, histories, predict_user, rows: list | None = None, **tag):
    """predict_user((user_id, cutoff), history, [(aspect, category), ...]) -> [value, ...]
    rows: if given, one dict per prediction is appended (user, aspect, category, gold, pred,
    raw = the model's own answer before mapping to this dataset's values), plus `tag`."""
    per = defaultdict(lambda: ([], []))
    for (uid, cutoff), g in examples.groupby(["user_id", "cutoff_ts"], sort=False):
        hist = [e for e in histories[uid] if e.ts < cutoff]
        preds = predict_user((uid, int(cutoff)), hist, list(zip(g.aspect, g.category, strict=True)))
        raw = getattr(predict_user, "raw", preds)
        for a, c, p, r, gold in zip(g.aspect, g.category, preds, raw, g.gold, strict=True):
            per[a][0].append(p)
            per[a][1].append(gold)
            if rows is not None:
                rows.append(
                    {
                        **tag,
                        "user_id": uid,
                        "cutoff_ts": int(cutoff),
                        "aspect": a,
                        "category": c,
                        "gold": gold,
                        "pred": p,
                        "raw": r,
                        "n_history": len(hist),
                    }
                )
    return report(dict(per))


def _embed_eval_users(cfg, layout, histories, pred) -> dict[tuple[str, int], object]:
    users = pd.read_parquet(layout.root / "eval" / "users.parquet")
    keys = [(u, int(c)) for u, c in zip(users.user_id, users.cutoff_ts, strict=True)]
    batch = int(cfg.eval.get("batch_size", 32))
    out = {}
    chunk = batch * 20  # bounded memory + progress output
    for s in tqdm(range(0, len(keys), chunk), desc="embed eval users", unit="chunk"):
        part = keys[s : s + chunk]
        hists = [[e for e in histories[u] if e.ts < c] for u, c in part]
        embs = pred.affinity_embeddings(hists, batch_size=batch)
        out.update(zip(part, embs, strict=True))
    return out


def evaluate(
    cfg, checkpoint: str | None = None, baselines: bool = True, predictions: list | None = None
) -> dict[str, dict[str, dict[str, float]]]:
    """predictions: if a list is given, every single prediction is appended to it (see _score),
    for error analysis; da-evaluate writes them to predictions.parquet."""
    layout = Layout.from_cfg(cfg)
    labels = LabelSpace.load(layout.labels)
    histories = load_histories(layout.events)

    def in_vocab(fn):
        # heuristics may name values outside the label space: those become <unk>
        # (an abstention), so every model chooses from the same vocabulary
        def wrapped(key, h, q):
            preds = wrapped.raw = fn(key, h, q)
            return [labels.aspects[a].canonical(p) for (a, _), p in zip(q, preds, strict=True)]

        return wrapped

    models = {}
    if baselines:
        split = SplitSpec.from_cfg(cfg)
        limit = split.train_limit_ts
        train_hist = [
            [e for e in histories[u] if e.ts < limit] for u in split.train_users(histories)
        ]
        mcv = MCV().fit(train_hist, labels.aspect_names)
        pmcv, mrv = PMCV(mcv), MRV(mcv)
        models |= {
            "MCV": in_vocab(lambda k, h, q: [mcv.predict(a, c) for a, c in q]),
            "PMCV": in_vocab(lambda k, h, q: [pmcv.predict(h, a, c) for a, c in q]),
            "MRV": in_vocab(lambda k, h, q: [mrv.predict(h, a, c) for a, c in q]),
        }
    if checkpoint:
        from ..inference import Predictor

        pred = Predictor.from_bundle(checkpoint, pick_device(cfg.train.device))
        if pred.labels.aspects.keys() != labels.aspects.keys():
            raise ValueError("checkpoint label space differs from this dataset's")
        # main row: always commits to a known value (like the baselines); the abstaining
        # variant lets "<unk>" win, trading recall for precision
        # in_vocab: a model trained with another normalizer (e.g. v1 on a v2 eval set) has its
        # answers mapped into this dataset's canonical values before scoring
        # the backbone runs ONCE per evaluation user (every policy shares the same users and
        # cutoffs), batched; each policy then only applies the small heads to cached embeddings
        embs = _embed_eval_users(cfg, layout, histories, pred)
        models["DeepAffinity"] = in_vocab(lambda k, h, q: pred.predict_from_embedding(embs[k], q))
        models["DeepAffinity-abstain"] = in_vocab(
            lambda k, h, q: pred.predict_from_embedding(embs[k], q, allow_unk=True)
        )
        if pred.labels.normalizer != labels.normalizer:
            print(
                f"note: checkpoint uses normalizer {pred.labels.normalizer}, this eval set "
                f"{labels.normalizer}; predictions are mapped to {labels.normalizer} values"
            )

    results: dict[str, dict[str, dict[str, float]]] = {}
    for pcfg in cfg.preprocess.eval_policies:
        policy = TargetPolicy.from_cfg(pcfg)
        d = layout.eval_dir(policy.name)
        read_manifest(d)
        examples = pd.read_parquet(d / "examples.parquet")
        results[policy.name] = {
            name: _score(examples, histories, fn, predictions, policy=policy.name, model=name)
            for name, fn in models.items()
        }
    return results


def eval_lineage(cfg, checkpoint: str | None, run_id: str | None = None) -> dict:
    """Eval-set lineage plus a pointer to the model's own training lineage."""
    layout = Layout.from_cfg(cfg)
    lin = build_lineage(cfg, layout, "eval", ["common", "train", "eval"], mlflow_run_id=run_id)
    if checkpoint:
        lin["checkpoint"] = checkpoint_identity(checkpoint)
    return lin


def checkpoint_identity(checkpoint: str) -> dict:
    """Who the scored model is. heads_sha256 fingerprints the exact weights cheaply (the heads
    file is small and changes with every training step), so cached results can be matched."""
    path = resolve_bundle_path(checkpoint)
    model = read_bundle_lineage(path)
    return {
        "path": rel_path(checkpoint),
        "heads_sha256": file_sha256(path / "heads.pt"),
        "train_run_id": model.get("mlflow_run_id"),
        "train_git_sha": model.get("git", {}).get("sha"),
        "train_config_hash": model.get("config_hash"),
        "train_data_root": model.get("data", {}).get("root"),
        "registry": model.get("registry"),
    }


def log_results(results: dict, out: Path, model_id: str | None = None) -> None:
    """model_id: the scored model's MLflow id; its own rows (DeepAffinity*) are linked to it, so
    they show on the model's page and the model in the run's Models field."""
    for policy, per_model in results.items():
        for model, metrics in per_model.items():
            mid = model_id if model.startswith("DeepAffinity") else None
            mlflow.log_metrics(
                {f"eval/{policy}/{model}/{k}": v for k, v in metrics.items()}, model_id=mid
            )
    mlflow.log_artifact(str(out / "results.json"))
    if (out / "predictions.parquet").exists():
        mlflow.log_artifact(str(out / "predictions.parquet"))


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    checkpoint = cfg.get("checkpoint")
    predictions: list[dict] = []
    results = evaluate(cfg, checkpoint, predictions=predictions)
    out = Path(cfg.eval.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_parquet(out / "predictions.parquet", index=False)
    setup_mlflow(cfg)
    with mlflow.start_run(run_name=cfg.run_name) as run:
        lineage = eval_lineage(cfg, checkpoint, run.info.run_id)
        (out / "results.json").write_text(json.dumps(results, indent=1))
        (out / "lineage.json").write_text(json.dumps(lineage, indent=1, default=str))
        mlflow.log_params({"eval.checkpoint": checkpoint or "none"})
        ck = lineage.get("checkpoint") or {}
        reg = ck.get("registry")
        mlflow.set_tags(
            str_tags(
                {
                    **summary_tags(lineage),
                    "stage": "eval",
                    "checkpoint.train_run_id": ck.get("train_run_id"),
                    "checkpoint.train_git_sha": ck.get("train_git_sha"),
                    "checkpoint.registry": f"{reg['name']}/{reg['version']}" if reg else None,
                }
            )
        )
        log_inputs(lineage, "evaluation")  # run's Datasets field: each policy's examples
        mlflow.log_dict(lineage, "lineage/lineage.json")
        mlflow.log_text(config_yaml(cfg), "lineage/config.yaml")
        log_results(results, out, model_id=registry.model_id(cfg, reg))
    for policy, per_model in results.items():
        for model, metrics in per_model.items():
            print(f"{policy:>16} {model:>20} mean F1 {metrics['mean/f1']:.4f}")
    print(f"eval set id {lineage.get('eval_set_id')}  ->  {out / 'results.json'}")
    print(f"every prediction (for error analysis): {out / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
