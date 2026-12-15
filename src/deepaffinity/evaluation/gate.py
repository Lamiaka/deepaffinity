"""Champion/challenger gate: promote a new model only if it beats the current champion.

    da-gate configs/x.yaml [candidate=checkpoints/<run>/final] [champion=<bundle>]

The candidate's results are reused from its last da-evaluate (eval.output_dir) when that run
scored the same weights on the same eval set (gate.reuse_results); otherwise it is scored here.
Both models are scored on the SAME eval set (this config's, identified by eval_set_id), so the
comparison is fair even if the champion was evaluated on something else before. The rule:

    candidate[gate.policy][gate.model][gate.metric] - champion[...] >= gate.min_delta

Pass: the candidate's registry version gets the alias "champion" (the old one keeps its tags).
A paired bootstrap over users (gate.bootstrap resamples, 0 = off) adds a 95% interval for the
delta to the report; it informs, the rule above still decides.

Fail: it gets "challenger". With no champion yet, the candidate is promoted. The decision,
both scores and the full lineage go to outputs/gate/<run>/gate_report.json, a tracking run
(stage=gate) and tags on the registry version. gate.fail_on_reject=true exits 1 on a reject,
for use in CI.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd

from .. import registry
from ..config import load_config
from ..features import UNK
from ..lineage import data_lineage, eval_set_id, file_sha256, read_bundle_lineage, summary_tags
from ..modeling.bundle import resolve_bundle_path
from ..preprocess.layout import Layout
from ..tracking import log_inputs, setup_mlflow, str_tags
from .analysis import paired_bootstrap
from .evaluate import eval_lineage, evaluate


def _score(results: dict, policy: str, model: str, metric: str) -> float:
    try:
        return float(results[policy][model][metric])
    except KeyError as e:
        raise KeyError(
            f"gate needs {policy}/{model}/{metric}; available policies: {list(results)}"
        ) from e


def cached_candidate_results(cfg, candidate: str) -> tuple[dict, dict] | None:
    """(results, lineage) from the last da-evaluate of this config, if it scored exactly this
    candidate (same heads file) on exactly the current eval set (same eval_set_id)."""
    out = Path(cfg.eval.output_dir)
    if not (out / "results.json").exists() or not (out / "lineage.json").exists():
        return None
    lin = json.loads((out / "lineage.json").read_text())
    ck = lin.get("checkpoint") or {}
    layout = Layout.from_cfg(cfg)
    policies = [p["name"] for p in cfg.preprocess.eval_policies]
    current = eval_set_id(data_lineage(layout, ["eval"], policies))
    heads = resolve_bundle_path(candidate) / "heads.pt"
    if lin.get("eval_set_id") != current or ck.get("heads_sha256") != file_sha256(heads):
        return None
    return json.loads((out / "results.json").read_text()), lin


def bootstrap_delta(
    cand: pd.DataFrame, champ: pd.DataFrame, policy: str, model: str, n_boot: int
) -> dict | None:
    """Paired bootstrap of the candidate-champion delta, or None if the rows don't line up."""

    def rows(df):
        df = df[(df.policy == policy) & (df.model == model) & (df.gold != UNK)]
        return df.reset_index(drop=True)

    try:
        return paired_bootstrap(rows(cand), rows(champ), n_boot=n_boot)
    except ValueError as e:  # e.g. predictions.parquet from an older eval set
        print(f"note: no bootstrap interval ({e})")
        return None


def decide(cand: float, champ: float | None, min_delta: float) -> tuple[str, str]:
    if champ is None:
        return "promote", "no champion yet"
    delta = cand - champ
    if delta >= min_delta:
        return "promote", f"delta {delta:+.4f} >= {min_delta}"
    return "reject", f"delta {delta:+.4f} < {min_delta}"


def gate(cfg, candidate: str, champion: str | None = None) -> dict:
    g = cfg.gate
    policy, model, metric = g.policy, g.model, g.metric
    reg = registry.enabled(cfg)

    champ_mv = None
    if champion is None and reg:
        champ_mv = registry.version_by_alias(cfg, "champion")
        if champ_mv is not None:
            champion = registry.bundle_for_version(champ_mv)

    cand_lin = read_bundle_lineage(resolve_bundle_path(candidate))
    cand_reg = cand_lin.get("registry")
    if champ_mv is not None and cand_reg and str(champ_mv.version) == cand_reg["version"]:
        raise ValueError(f"candidate is already the champion ({cand_reg})")

    cached = cached_candidate_results(cfg, candidate) if g.get("reuse_results", True) else None
    cand_rows: list[dict] = []
    if cached:
        cand_res, cand_eval_lin = cached
        print(f"candidate: reusing {cfg.eval.output_dir}/results.json (same model, same eval set)")
        saved = Path(cfg.eval.output_dir) / "predictions.parquet"
        cand_preds = pd.read_parquet(saved) if saved.exists() else None
    else:
        cand_res = evaluate(cfg, candidate, baselines=True, predictions=cand_rows)
        cand_eval_lin, cand_preds = None, pd.DataFrame(cand_rows)
    champ_rows: list[dict] = []
    champ_res = None
    if champion:
        champ_res = evaluate(cfg, champion, baselines=False, predictions=champ_rows)
    c = _score(cand_res, policy, model, metric)
    ch = _score(champ_res, policy, model, metric) if champ_res else None
    decision, reason = decide(c, ch, g.min_delta)
    boot = None
    n_boot = int(g.get("bootstrap", 2000))
    if champ_res and n_boot and cand_preds is not None and metric == "mean/f1":
        boot = bootstrap_delta(cand_preds, pd.DataFrame(champ_rows), policy, model, n_boot)

    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rule": {"policy": policy, "model": model, "metric": metric, "min_delta": g.min_delta},
        "decision": decision,
        "reason": reason,
        "bootstrap": boot,
        "candidate": {
            "bundle": registry.rel_path(candidate),
            "registry": cand_reg,
            "score": c,
            "results": cand_res,
            "results_from": (
                f"{cfg.eval.output_dir}/results.json (eval run "
                f"{cand_eval_lin.get('mlflow_run_id')})"
                if cand_eval_lin
                else "scored by this gate"
            ),
        },
        "champion": {
            "bundle": registry.rel_path(champion) if champion else None,
            "registry": (
                {"name": champ_mv.name, "version": str(champ_mv.version)} if champ_mv else None
            ),
            "score": ch,
            "results": champ_res,
        },
    }

    setup_mlflow(cfg)
    out = Path(cfg.get("gate", {}).get("output_dir") or f"outputs/gate/{cfg.run_name}")
    out.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name=cfg.run_name) as run:
        run_id = run.info.run_id
        if cand_eval_lin:  # already hashed by da-evaluate: reuse instead of re-hashing the data
            lineage = {**cand_eval_lin, "stage": "gate", "mlflow_run_id": run_id}
        else:
            lineage = eval_lineage(cfg, candidate, run_id)
        report["eval_set_id"] = lineage.get("eval_set_id")
        report["lineage"] = lineage
        (out / "gate_report.json").write_text(json.dumps(report, indent=1, default=str))

        mlflow.set_tags(
            str_tags(
                {
                    **summary_tags(lineage),
                    "stage": "gate",
                    "gate.decision": decision,
                    "gate.reason": reason,
                    "checkpoint.train_run_id": cand_lin.get("mlflow_run_id"),
                }
            )
        )
        log_inputs(lineage, "evaluation")  # run's Datasets field: the eval set it decided on
        # scores linked to each model: Models field of the run, metrics on the model pages
        champ_info = {"name": champ_mv.name, "version": str(champ_mv.version)} if champ_mv else None
        mlflow.log_metrics({"gate/candidate": c}, model_id=registry.model_id(cfg, cand_reg))
        if ch is not None:
            mlflow.log_metrics({"gate/champion": ch}, model_id=registry.model_id(cfg, champ_info))
            mlflow.log_metrics({"gate/delta": c - ch})
        if boot:
            mlflow.log_metrics(
                {"gate/delta_ci95_low": boot["ci95_low"], "gate/delta_ci95_high": boot["ci95_high"]}
            )
        mlflow.log_artifact(str(out / "gate_report.json"))

    if reg and cand_reg:
        alias = "champion" if decision == "promote" else "challenger"
        registry.set_alias(cfg, cand_reg, alias)
        registry.set_version_tags(
            cfg,
            cand_reg,
            {
                "gate.decision": decision,
                "gate.reason": reason,
                f"gate.{policy}.{model}.{metric}": f"{c:.4f}",
                "gate.eval_set_id": report["eval_set_id"],
                "gate.vs_version": report["champion"]["registry"]["version"] if champ_mv else "",
            },
        )
        report["alias"] = alias
    elif reg:
        print(
            "note: candidate bundle has no registry version (trained before the registry "
            "was enabled?); decision recorded in the report only"
        )
    return report


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    candidate = cfg.get("candidate") or cfg.get("checkpoint") or f"{cfg.train.output_dir}/final"
    report = gate(cfg, candidate, cfg.get("champion"))
    ch = report["champion"]["score"]
    print(
        f"candidate {report['candidate']['score']:.4f}  champion "
        f"{'-' if ch is None else f'{ch:.4f}'}  ->  {report['decision'].upper()} "
        f"({report['reason']}); eval set {report['eval_set_id']}"
    )
    if b := report.get("bootstrap"):
        print(f"delta 95% CI [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] (paired bootstrap)")
    if report["decision"] == "reject" and cfg.gate.get("fail_on_reject", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
