"""Copy runs from a pulled cloud job's MLflow store into your local one.

A cloud job tracks into its own sqlite file (no shared server needed). After `da-cloud pull`
its runs are copied here with params, tags, full metric histories (incl. system/* metrics),
dataset inputs and artefacts, into the experiment of the same name. The copy is tagged
`cloud.source_run_id` and re-importing is a no-op, so pulling a live run twice is safe only
after it finished (a run that is still running is skipped).
"""

from __future__ import annotations

from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param

SOURCE_TAG = "cloud.source_run_id"
BATCH = 900


def _local_artifacts(src_run, state_dir: Path) -> Path | None:
    """The job wrote artefacts under its own absolute path; find them in the pulled copy."""
    uri = src_run.info.artifact_uri
    if "mlruns/" not in uri:
        return None
    path = state_dir / "mlruns" / uri.split("mlruns/", 1)[1]
    return path if path.exists() else None


def import_runs(state_dir: Path, dest_uri: str, extra_tags: dict | None = None) -> list[dict]:
    """Import every finished run of <state_dir>/mlflow.db into dest_uri. Returns
    [{"source": id, "dest": id, "name": run name, "stage": tag}] (skipped runs omitted)."""
    state_dir = Path(state_dir)
    src = MlflowClient(f"sqlite:///{state_dir.resolve()}/mlflow.db")
    dst = MlflowClient(dest_uri)
    done = []
    for exp in src.search_experiments():
        dexp = dst.get_experiment_by_name(exp.name)
        dexp_id = dexp.experiment_id if dexp else dst.create_experiment(exp.name)
        for run in src.search_runs([exp.experiment_id], max_results=10_000):
            if run.info.status == "RUNNING":
                print(f"skip {run.info.run_name}: still running")
                continue
            seen = dst.search_runs([dexp_id], f"tags.`{SOURCE_TAG}` = '{run.info.run_id}'")
            if seen:
                done.append(
                    {
                        "source": run.info.run_id,
                        "dest": seen[0].info.run_id,
                        "name": run.info.run_name,
                        "stage": run.data.tags.get("stage"),
                    }
                )
                continue
            tags = {**run.data.tags, SOURCE_TAG: run.info.run_id, **(extra_tags or {})}
            new = dst.create_run(
                dexp_id, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name
            )
            rid = new.info.run_id
            params = [Param(k, v) for k, v in run.data.params.items()]
            for i in range(0, len(params), 100):
                dst.log_batch(rid, params=params[i : i + 100])
            metrics: list[Metric] = []
            for key in run.data.metrics:
                metrics += src.get_metric_history(run.info.run_id, key)
            for i in range(0, len(metrics), BATCH):
                dst.log_batch(rid, metrics=metrics[i : i + BATCH])
            full = src.get_run(run.info.run_id)
            if full.inputs and full.inputs.dataset_inputs:
                dst.log_inputs(rid, datasets=full.inputs.dataset_inputs)
            if art := _local_artifacts(run, state_dir):
                dst.log_artifacts(rid, str(art))
            dst.set_terminated(rid, run.info.status, end_time=run.info.end_time)
            done.append(
                {
                    "source": run.info.run_id,
                    "dest": rid,
                    "name": run.info.run_name,
                    "stage": run.data.tags.get("stage"),
                }
            )
            print(f"imported {run.info.run_name} ({run.data.tags.get('stage')}) -> {rid}")
    return done


__all__ = ["import_runs", "SOURCE_TAG"]
