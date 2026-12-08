"""Model card (Hub README.md) generated from a bundle's lineage, results and gate report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .lineage import read_bundle_lineage

INTRO = """Open replication of DeepAffinity (arXiv 2609.02468): predicts the brand, size and colour
of a user's next purchase in a category from their time-ordered purchase history.
SmolLM2-135M backbone, a [CLS] Affinity Embedding after every event, a category embedding and
one linear head per aspect. Trained on public Amazon review data, not the paper's eBay data."""


def _load(path: str | Path | None) -> dict[str, Any] | None:
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return None


def results_table(results: dict, metric: str = "mean/f1") -> str:
    models = sorted({m for per in results.values() for m in per})
    lines = ["| eval policy | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for policy, per in results.items():
        cells = [f"{per[m][metric]:.3f}" if m in per else "" for m in models]
        lines.append(f"| {policy} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(
    bundle: str | Path,
    repo_id: str,
    results: str | Path | None = None,
    gate_report: str | Path | None = None,
    code_url: str | None = None,
) -> str:
    lin = read_bundle_lineage(bundle)
    meta = _load(Path(bundle) / "bundle.json") or {}
    res = _load(results)
    gate = _load(gate_report)
    git = lin.get("git", {})
    data = lin.get("data", {})
    train_m = (data.get("train") or {}).get("manifest", {})
    common_m = (data.get("common") or {}).get("manifest", {})
    train_s, common_s = train_m.get("stats", {}), common_m.get("stats", {})
    env = lin.get("env", {})
    sha = git.get("sha", "unknown")
    code = code_url or git.get("remote") or ""
    if code.startswith("git@github.com:"):
        code = "https://github.com/" + code.removeprefix("git@github.com:")
    code = code.removesuffix(".git")
    commit_link = f"[{sha[:10]}]({code}/tree/{sha})" if code.startswith("http") else sha[:10]

    out = [
        "---",
        "library_name: transformers",
        "tags: [recommendation, ecommerce, deepaffinity, smollm2, preference-prediction]",
        "base_model: HuggingFaceTB/SmolLM2-135M",
        "---",
        f"# {repo_id}",
        "",
        INTRO,
        "",
        "```python",
        "from deepaffinity.inference import Predictor",
        f'p = Predictor.from_bundle("{repo_id}")',
        'p.predict_proba(history, category="Clothing, Shoes & Jewelry > Women > Shoes")',
        "```",
        "",
        "## Results",
    ]
    if res:
        out += ["", "Mean micro-F1 over aspects; gold `<unk>` excluded.", "", results_table(res)]
    else:
        out += ["", "No evaluation results attached to this upload."]
    if gate:
        out += [
            "",
            f"**Promotion gate:** {gate['decision']} ({gate['reason']}) on "
            f"`{gate['rule']['policy']}` {gate['rule']['model']} {gate['rule']['metric']}, "
            f"eval set `{gate.get('eval_set_id')}`.",
        ]
    out += [
        "",
        "## Lineage",
        "",
        "| | |",
        "|---|---|",
        f"| code | {commit_link}{' (uncommitted changes)' if git.get('dirty') else ''} |",
        f"| config hash | `{lin.get('config_hash', '')}` (full config in `config.yaml`) |",
        f"| training run | `{lin.get('run_name', '')}`, MLflow run `{lin.get('mlflow_run_id')}` |",
        f"| registry | {(lin.get('registry') or {}).get('name', '-')} "
        f"v{(lin.get('registry') or {}).get('version', '-')} |",
        f"| data | `{data.get('root', '')}`, normalizer `{train_m.get('normalizer', 'v1')}` |",
        f"| training users | {train_s.get('users', '?')} "
        f"(unk rate {train_s.get('unk_rate', '?')}) |",
        f"| events / users | {common_s.get('events', '?')} / {common_s.get('users', '?')} |",
        f"| steps | {lin.get('step', '?')} |",
        f"| text format | `{json.dumps(meta.get('text_format', {}))}` |",
        f"| torch / transformers | {env.get('torch')} / {env.get('transformers')} |",
        "",
        "Every file hash, manifest and package version is in `lineage.json` in this repo.",
        "",
        "## Limitations",
        "",
        "Amazon review data stands in for eBay purchases, so a review is a proxy for a purchase "
        "and sizes/colours come from the review's variant field. Scaled down from the paper "
        "(fewer steps, shorter context). Research use only.",
        "",
    ]
    return "\n".join(out)
