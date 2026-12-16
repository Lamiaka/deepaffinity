"""Experiment bookkeeping, so every new model or data version follows the same steps.

da-new <name> --from configs/fashion_5core_norm.yaml [--data-version v3-foo] [--question ...]
    -> configs/<name>.yaml (inherits the parent, run_name=<name>)
       labbook/NNN-<name>.md (filled-in template with the commands) + a row in the index

da-archive configs/<name>.yaml [checkpoint=<bundle>]
    -> results/<date>_<run_name>/: results.json, eval + model lineage, config.yaml,
       bundle.json, preprocessing manifests, gate report, params.csv, train_metrics.csv
       (small files, committed to git as the record of the run)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

LABBOOK = Path("labbook")
RESULTS = Path("results")
CONFIGS = Path("configs")


# da-new ---------------------------------------------------------------------------------
def next_page_number(labbook: Path = LABBOOK) -> int:
    nums = [int(m.group(1)) for p in labbook.glob("*.md") if (m := re.match(r"(\d{3})-", p.name))]
    return max(nums, default=-1) + 1


def config_text(name: str, parent: Path, data_version: str | None, note: str) -> str:
    lines = [f"# {note}" if note else f"# Experiment {name}", f"base: {parent.name}", ""]
    lines.append(f"run_name: {name}")
    if data_version:
        lines += [
            "data:",
            f"  version: {data_version}  # new data folder, never overwritten",
        ]
    else:
        lines += [
            "# Same data version as the parent: only change model/train settings here.",
            "# Changing data.* or preprocess.* needs a new data.version (preprocessing refuses",
            "# to overwrite a version built with other settings).",
        ]
    lines += ["", "# overrides go here, e.g.", "# train:", "#   max_steps: 5000", ""]
    return "\n".join(lines)


def labbook_page(num: int, name: str, cfg_path: Path, question: str, new_data: bool) -> str:
    prep = f"make preprocess CONFIG={cfg_path}\n" if new_data else ""
    return f"""# {num:03d}: {name}

- **Date:** planned {time.strftime("%Y-%m-%d")}
- **Question:** {question or "what are we trying to learn?"}
- **Hypothesis:**
- **Config:** `{cfg_path}`
- **MLflow run:** `{name}` (git SHA, data hashes and registry version are recorded automatically)

## Commands

```
{prep}da-train {cfg_path}
da-evaluate {cfg_path} checkpoint=checkpoints/{name}/final
da-gate {cfg_path}
da-archive {cfg_path}
```

## Result

## Learnings

## Next steps
"""


def add_index_row(num: int, name: str, page: str, labbook: Path = LABBOOK) -> None:
    index = labbook / "README.md"
    if not index.exists():
        return
    lines = index.read_text().rstrip("\n").split("\n")
    row = f"| {num:03d} | {name} | to run | pending | [{num:03d}]({page}) |"
    last = max((i for i, ln in enumerate(lines) if ln.startswith("|")), default=len(lines) - 1)
    lines.insert(last + 1, row)  # end of the index table; sections below it stay below
    index.write_text("\n".join(lines) + "\n")


def new(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="da-new", description=__doc__.split("\n\n")[1])
    ap.add_argument("name", help="run name, e.g. fashion-len512 (letters, digits, - _ .)")
    ap.add_argument("--from", dest="parent", required=True, help="config to inherit from")
    ap.add_argument("--data-version", help="new data.version if data/preprocessing change")
    ap.add_argument("--question", default="", help="one line for the lab book")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.name):
        raise SystemExit("name: letters, digits, '-', '_' and '.' only")
    parent = Path(a.parent)
    if not parent.exists():
        raise SystemExit(f"{parent} not found")
    cfg_path = parent.parent / f"{a.name}.yaml"
    if cfg_path.exists():
        raise SystemExit(f"{cfg_path} already exists")
    cfg_path.write_text(config_text(a.name, parent, a.data_version, a.question))
    num = next_page_number()
    page = f"{num:03d}-{a.name}.md"
    LABBOOK.mkdir(exist_ok=True)
    (LABBOOK / page).write_text(
        labbook_page(num, a.name, cfg_path, a.question, bool(a.data_version))
    )
    add_index_row(num, a.name, page)
    print(f"created {cfg_path} and {LABBOOK / page}")


# da-archive -----------------------------------------------------------------------------
def _copy(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        return True
    return False


def _mlflow_exports(cfg, run_id: str | None, out: Path) -> str | None:
    """params.csv + train_metrics.csv from the training run; returns the run id used."""
    try:
        from mlflow import MlflowClient

        from .tracking import setup_mlflow

        setup_mlflow(cfg)
        c = MlflowClient()
        if not run_id:  # bundles from before lineage: find the latest run with this name
            exp = c.get_experiment_by_name(cfg.tracking.experiment)
            runs = c.search_runs(
                [exp.experiment_id],
                f"attributes.run_name = '{cfg.run_name}'",
                order_by=["attributes.start_time DESC"],
            )
            runs = [r for r in runs if "train/loss" in r.data.metrics]
            if not runs:
                return None
            run_id = runs[0].info.run_id
        run = c.get_run(run_id)
        with open(out / "params.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "value"])
            w.writerows(sorted(run.data.params.items()))
        with open(out / "train_metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "metric", "value"])
            for key in sorted(k for k in run.data.metrics if k.startswith("train/")):
                for m in c.get_metric_history(run_id, key):
                    w.writerow([m.step, key, m.value])
        return run_id
    except Exception as e:  # archiving should not fail because tracking is unavailable
        print(f"note: could not export MLflow params/metrics ({e!r})")
        return None


def archive(cfg, checkpoint: str | None = None, dest: Path | None = None) -> Path:
    from .lineage import read_bundle_lineage
    from .preprocess.layout import Layout

    checkpoint = Path(checkpoint or cfg.get("checkpoint") or f"{cfg.train.output_dir}/final")
    out = dest or RESULTS / f"{time.strftime('%Y-%m-%d')}_{cfg.run_name}"
    out.mkdir(parents=True, exist_ok=True)
    ev = Path(cfg.eval.output_dir)
    if not _copy(ev / "results.json", out / "results.json"):
        print(f"note: {ev / 'results.json'} missing; run da-evaluate first")
    _copy(ev / "lineage.json", out / "eval_lineage.json")
    for name, target in (
        ("lineage.json", "model_lineage.json"),
        ("bundle.json", "bundle.json"),
        ("config.yaml", "config.yaml"),
    ):
        _copy(checkpoint / name, out / target)
    gate_dir = cfg.get("gate", {}).get("output_dir")
    if gate_dir:
        _copy(Path(gate_dir) / "gate_report.json", out / "gate_report.json")
    layout = Layout.from_cfg(cfg)
    stage_dirs = {"common": layout.common, "train": layout.train, "eval": layout.eval_root}
    for stage, d in stage_dirs.items():
        _copy(d / "manifest.json", out / "manifests" / f"{stage}.json")
    lin = read_bundle_lineage(checkpoint)
    run_id = _mlflow_exports(cfg, lin.get("mlflow_run_id"), out)
    summary = {
        "run_name": cfg.run_name,
        "archived": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": str(checkpoint),
        "data": str(layout.root),
        "git_sha": lin.get("git", {}).get("sha"),
        "mlflow_run_id": run_id,
        "registry": lin.get("registry"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return out


def archive_main(argv: list[str] | None = None) -> None:
    from .config import load_config

    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config(argv[0], argv[1:])
    out = archive(cfg)
    print(f"archived to {out}/ ; commit it with the lab book page")
