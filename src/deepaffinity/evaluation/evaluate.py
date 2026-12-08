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

import pandas as pd

from ..config import load_config
from ..device import pick_device
from ..features import LabelSpace
from ..preprocess.common import load_histories
from ..preprocess.layout import Layout
from ..preprocess.manifest import read_manifest
from ..preprocess.split import SplitSpec
from ..preprocess.targets import TargetPolicy
from ..tracking import make_tracker
from .heuristics import MCV, MRV, PMCV
from .metrics import report


def _score(examples: pd.DataFrame, histories, predict_user) -> dict[str, float]:
    """predict_user(history, [(aspect, category), ...]) -> [value, ...]"""
    per = defaultdict(lambda: ([], []))
    for (uid, cutoff), g in examples.groupby(["user_id", "cutoff_ts"], sort=False):
        hist = [e for e in histories[uid] if e.ts < cutoff]
        preds = predict_user(hist, list(zip(g.aspect, g.category, strict=True)))
        for a, p, gold in zip(g.aspect, preds, g.gold, strict=True):
            per[a][0].append(p)
            per[a][1].append(gold)
    return report(dict(per))


def evaluate(cfg, checkpoint: str | None = None) -> dict[str, dict[str, dict[str, float]]]:
    layout = Layout.from_cfg(cfg)
    labels = LabelSpace.load(layout.labels)
    split = SplitSpec.from_cfg(cfg)
    histories = load_histories(layout.events)
    limit = split.train_limit_ts
    train_hist = [[e for e in histories[u] if e.ts < limit] for u in split.train_users(histories)]
    mcv = MCV().fit(train_hist, labels.aspect_names)
    pmcv, mrv = PMCV(mcv), MRV(mcv)

    def in_vocab(fn):
        # heuristics may name values outside the label space: those become <unk>
        # (an abstention), so every model chooses from the same vocabulary
        def wrapped(h, q):
            preds = fn(h, q)
            return [labels.aspects[a].canonical(p) for (a, _), p in zip(q, preds, strict=True)]

        return wrapped

    models = {
        "MCV": in_vocab(lambda h, q: [mcv.predict(a, c) for a, c in q]),
        "PMCV": in_vocab(lambda h, q: [pmcv.predict(h, a, c) for a, c in q]),
        "MRV": in_vocab(lambda h, q: [mrv.predict(h, a, c) for a, c in q]),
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
        models["DeepAffinity"] = in_vocab(pred.predict_many)
        models["DeepAffinity-abstain"] = in_vocab(
            lambda h, q: pred.predict_many(h, q, allow_unk=True)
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
            name: _score(examples, histories, fn) for name, fn in models.items()
        }
    return results


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    checkpoint = cfg.get("checkpoint")
    results = evaluate(cfg, checkpoint)
    out = Path(cfg.eval.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    tracker = make_tracker(cfg.tracking)
    tracker.log_params({"eval.checkpoint": checkpoint or "none"})
    for policy, per_model in results.items():
        for model, metrics in per_model.items():
            tracker.log_metrics({f"eval/{policy}/{model}/{k}": v for k, v in metrics.items()})
            print(f"{policy:>16} {model:>12} mean F1 {metrics['mean/f1']:.4f}")
    tracker.log_artifact(str(out / "results.json"))
    tracker.close()


if __name__ == "__main__":
    main()
