"""DeepAffinity dashboard: training curves, eval F1, data stats and per-user histories.

    streamlit run app/dashboard.py            (from the repo root)

Reads only what the pipeline already writes: MLflow runs and registry (through the mlflow API,
so any tracking server works), outputs/eval/*/results.json, the stage manifests and the
processed parquet files. A model checkpoint is optional and only used on the Users page.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # configs use repo-relative paths

from deepaffinity import registry  # noqa: E402
from deepaffinity.config import load_config  # noqa: E402
from deepaffinity.features.schema import Event  # noqa: E402
from deepaffinity.preprocess.layout import Layout  # noqa: E402
from deepaffinity.preprocess.split import SplitSpec  # noqa: E402
from deepaffinity.preprocess.targets import (  # noqa: E402
    TargetPolicy,
    training_targets,
)
from deepaffinity.tracking import tracking_uri  # noqa: E402

st.set_page_config(page_title="DeepAffinity", layout="wide")


# ----------------------------------------------------------------------------- helpers
def fmt_ts(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    return datetime.fromtimestamp(int(ts), UTC).strftime("%Y-%m-%d %H:%M")


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(ttl=30)
def mlflow_runs(uri: str) -> pd.DataFrame:
    """All active runs, newest first: run_id, label, params.*, metrics.* (latest values).
    Uses an explicit MlflowClient(uri), never the global tracking URI, so switching configs in
    the sidebar cannot leak one store into another."""
    c = MlflowClient(uri)
    exps = [e.experiment_id for e in c.search_experiments()]
    runs = c.search_runs(exps, order_by=["attributes.start_time DESC"]) if exps else []
    rows = [
        {
            "run_id": r.info.run_id,
            # no ":" in labels: they become chart column names
            "label": f"{r.info.run_name} · {fmt_ts(r.info.start_time / 1000).replace(':', 'h')}",
            **{f"params.{k}": v for k, v in r.data.params.items()},
            **{f"metrics.{k}": v for k, v in r.data.metrics.items()},
        }
        for r in runs
    ]
    return pd.DataFrame(rows)


@st.cache_data(ttl=30)
def metric_history(uri: str, run_ids: tuple[str, ...], keys: tuple[str, ...]) -> pd.DataFrame:
    """Every logged step of `keys` for `run_ids`: columns run_id, key, step, value."""
    c = MlflowClient(uri)
    rows = [
        {"run_id": r, "key": k, "step": m.step, "value": m.value}
        for r in run_ids
        for k in keys
        for m in c.get_metric_history(r, k)
    ]
    return pd.DataFrame(rows, columns=["run_id", "key", "step", "value"])


@st.cache_data(ttl=30)
def model_versions(uri: str, name: str) -> pd.DataFrame:
    """Registry versions of `name`, newest first, with aliases and gate / Hub tags."""
    c = MlflowClient(uri)
    try:  # search_model_versions does not fill in aliases; the registered model has them
        aliases = c.get_registered_model(name).aliases  # {"champion": "3", ...}
    except MlflowException:
        return pd.DataFrame()
    rows = [
        {
            "version": int(v.version),
            "aliases": ", ".join(a for a, ver in aliases.items() if str(ver) == str(v.version)),
            "created (UTC)": fmt_ts(v.creation_timestamp / 1000),
            "run_id": v.run_id,
            **v.tags,
        }
        for v in c.search_model_versions(f"name = '{name}'")
    ]
    return pd.DataFrame(rows).sort_values("version", ascending=False) if rows else pd.DataFrame()


def eval_table(results: dict) -> pd.DataFrame:
    """results[policy][model][metric] -> one row per (policy, model)."""
    rows = []
    for policy, per_model in results.items():
        for model, m in per_model.items():
            rows.append({"policy": policy, "model": model, **m})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    lead = ["policy", "model", "mean/f1"]
    f1 = sorted(c for c in df.columns if c.endswith("/f1") and c != "mean/f1")
    rest = [c for c in df.columns if c not in lead + f1]
    return df[lead + f1 + rest]


def eval_from_mlflow(run: pd.Series) -> dict:
    """metrics.eval/<policy>/<model>/<metric> columns of one run -> nested results dict."""
    out: dict = {}
    for col, value in run.items():
        if col.startswith("metrics.eval/") and pd.notna(value):
            _, policy, model, metric = col.removeprefix("metrics.").split("/", 3)
            out.setdefault(policy, {}).setdefault(model, {})[metric] = value
    return out


@st.cache_data
def user_ids(path: str) -> list[str]:
    return pd.read_parquet(path, columns=["user_id"]).user_id.tolist()


@st.cache_data
def user_events(path: str, uid: str) -> list[dict]:
    df = pd.read_parquet(path, filters=[("user_id", "==", uid)])
    df = df.sort_values("ts", kind="stable")
    return [
        dict(
            ts=int(r.ts),
            event_type=r.event_type,
            text=r.text,
            category=r.category,
            aspects=json.loads(r.aspects),
        )
        for r in df.itertuples(index=False)
    ]


@st.cache_resource
def load_predictor(path: str):
    from deepaffinity.inference import Predictor

    return Predictor.from_bundle(path, device="cpu")


def to_events(records: list[dict]) -> list[Event]:
    return [
        Event(r["ts"], r["event_type"], r["text"], r["category"], r["aspects"]) for r in records
    ]


def history_frame(records: list[dict], aspects: list[str], cutoff: int | None) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(records):
        rows.append(
            {
                "#": i,
                "time (UTC)": fmt_ts(r["ts"]),
                "part": "" if cutoff is None else ("history" if r["ts"] < cutoff else "future"),
                "type": r["event_type"],
                "title": r["text"],
                "category": r["category"],
                **{a: r["aspects"].get(a, "") for a in aspects},
            }
        )
    return pd.DataFrame(rows)


def checkpoints() -> list[str]:
    found = sorted(ROOT.glob("checkpoints/**/bundle.json")) + sorted(
        ROOT.glob("outputs/**/bundle.json")
    )
    return [str(p.parent.relative_to(ROOT)) for p in found]


# ----------------------------------------------------------------------------- error analysis
# fixed colour per model (never by rank), so a model keeps its colour across charts and runs
MODEL_COLORS = {
    "DeepAffinity": "#257de0",
    "MCV": "#f47230",
    "PMCV": "#00b894",
    "MRV": "#f2a600",
    "DeepAffinity-abstain": "#6a4ce2",
}
SLICES = [
    ("history", "By history length (past purchases before the cutoff)"),
    ("repeat", "Repeat vs new value (did the user buy the gold value before?)"),
    ("category_support", "By category support (training purchases on the exact path)"),
]


def model_order(models) -> list[str]:
    models = set(models)
    return [m for m in MODEL_COLORS if m in models] + sorted(models - set(MODEL_COLORS))


def slice_chart(t: pd.DataFrame, by: str, order: list[str], models: list[str]):
    """Grouped bars: F1 per segment, one bar per model."""
    import altair as alt

    return (
        alt.Chart(t)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(f"{by}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=models),
            y=alt.Y("f1:Q", title="micro-F1"),
            color=alt.Color(
                "model:N",
                sort=models,
                scale=alt.Scale(
                    domain=models, range=[MODEL_COLORS.get(m, "#888888") for m in models]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                by,
                "model",
                alt.Tooltip("f1:Q", format=".3f"),
                alt.Tooltip("n:Q", title="targets"),
            ],
        )
        .properties(height=260)
    )


@st.cache_data
def analysis_predictions(path: str, policy: str) -> pd.DataFrame:
    from deepaffinity.evaluation.analysis import read_predictions

    return read_predictions(path, policy)


@st.cache_data
def config_for_run(run_name: str) -> str | None:
    """The config whose run_name made this analysis (its data version holds the users)."""
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        rel = str(p.relative_to(ROOT))
        try:
            if load_config(rel).run_name == run_name:
                return rel
        except Exception:  # noqa: BLE001 - a broken config must not break the page
            continue
    return None


def outcome(df: pd.DataFrame) -> pd.Series:
    from deepaffinity.features import UNK

    made = df.pred.notna() & (df.pred != UNK)
    return pd.Series(
        np.select([~made, df.pred == df.gold], ["abstained", "correct"], "wrong"), index=df.index
    )


def leaf(category: str) -> str:
    return category.rsplit(" > ", 1)[-1]


# ----------------------------------------------------------------------------- sidebar
configs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("*.yaml"))
preferred = "configs/fashion_5core.yaml"
default = configs.index(preferred) if preferred in configs else 0
cfg_path = st.sidebar.selectbox("Config", configs, index=default)
cfg = load_config(cfg_path)
layout = Layout.from_cfg(cfg)
aspects = list(cfg.data.aspects)
st.sidebar.caption(f"Data: `{layout.root}`  \nRun name: `{cfg.run_name}`")
page = st.sidebar.radio(
    "Page",
    ["Training", "Evaluation", "Error analysis", "Models", "Data", "Users", "Playground"],
)

uri = tracking_uri(cfg) or "sqlite:///mlflow.db"

# ----------------------------------------------------------------------------- training
if page == "Training":
    st.header("Training")
    runs = mlflow_runs(uri)
    if runs.empty:
        st.info(f"No MLflow runs in `{uri}` yet. Run `da-train {cfg_path}`.")
        st.stop()
    if "metrics.train/loss" in runs:
        runs = runs[runs["metrics.train/loss"].notna()]
    else:
        runs = runs.iloc[:0]
    if runs.empty:
        st.info("No run has logged train/loss yet (it is logged every train.log_every steps).")
        st.stop()
    chosen = st.multiselect("Runs", runs.label.tolist(), default=runs.label.tolist()[:1])
    sel = runs[runs.label.isin(chosen)]
    metric_cols = [c for c in sel.columns if c.startswith("metrics.") and sel[c].notna().any()]
    keys = sorted(
        k for k in (c.removeprefix("metrics.") for c in metric_cols) if not k.startswith("eval/")
    )
    m = metric_history(uri, tuple(sel.run_id), tuple(keys))
    m["run"] = m.run_id.map(dict(zip(sel.run_id, sel.label, strict=True)))
    if not keys:
        st.info("These runs have no step metrics yet (loss is logged every train.log_every steps).")
    for key in keys:
        wide = m[m.key == key].pivot_table(index="step", columns="run", values="value")
        st.subheader(key)
        st.line_chart(wide)
    if "val/loss" not in keys:
        st.caption("No validation loss logged yet: only train/loss and train/lr exist for now.")

    st.subheader("Run parameters")
    if not sel.empty:
        params = [c for c in sel.columns if c.startswith("params.")]
        wide = sel.set_index("label")[params].T.rename(index=lambda c: c.removeprefix("params."))
        only_diff = st.checkbox("Only parameters that differ", value=len(sel) > 1)
        if only_diff and wide.shape[1] > 1:
            wide = wide[wide.nunique(axis=1, dropna=False) > 1]
        st.dataframe(wide, width="stretch")

# ----------------------------------------------------------------------------- evaluation
elif page == "Evaluation":
    st.header("Evaluation (micro-F1 per aspect; gold <unk> excluded from f1)")
    sources = {str(p.relative_to(ROOT)): p for p in sorted(ROOT.glob("outputs/**/results.json"))}
    runs = mlflow_runs(uri)
    for _, r in runs.iterrows():
        sources[f"MLflow: {r.label}"] = r
    if not sources:
        st.info(f"No results yet. Run `da-evaluate {cfg_path} checkpoint=checkpoints/<run>/final`.")
        st.stop()
    src = st.selectbox("Results", list(sources))
    if isinstance(sources[src], Path):
        results = json.loads(sources[src].read_text())
    else:
        results = eval_from_mlflow(sources[src])
    df = eval_table(results)
    if df.empty:
        st.info("This run has no eval metrics (it is probably a training run).")
        st.stop()
    metric = st.selectbox("Metric", [c for c in df.columns if c not in ("policy", "model")])
    st.subheader(f"{metric}: policy x model")
    st.dataframe(
        df.pivot_table(index="policy", columns="model", values=metric)
        .style.format("{:.4f}")
        .highlight_max(axis=1, color="#cfe8cf"),
        width="stretch",
    )
    st.bar_chart(df.pivot_table(index="policy", columns="model", values=metric))
    st.subheader("All metrics")
    st.dataframe(df, width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- error analysis
elif page == "Error analysis":
    from deepaffinity.evaluation.analysis import HISTORY_LABELS, KEYS, SUPPORT_LABELS

    st.header("Error analysis")
    files = sorted(ROOT.glob("outputs/analysis/**/analysis.json"))
    if not files:
        st.info(f"No analysis yet. Run `da-analyze {cfg_path}` after `da-evaluate`.")
        st.stop()
    names = [str(p.parent.relative_to(ROOT / "outputs/analysis")) for p in files]
    mine = str(Path(*([layout.eval_set] if layout.eval_set else []), cfg.run_name))
    choice = st.selectbox(
        "Analysis (outputs/analysis/[<eval set>/]<run>)",
        names,
        index=names.index(mine) if mine in names else len(names) - 1,
    )
    run = Path(choice).name
    rep = json.loads(files[names.index(choice)].read_text())
    st.caption(
        f"Policy `{rep['policy']}` · predictions `{rep['predictions']}` · micro-F1 with gold "
        "<unk> excluded; a predicted <unk> is an abstention. Made by `da-analyze`."
    )
    overall = pd.DataFrame(rep["overall"])
    all_models = model_order(overall.model)
    ea_aspects = sorted(set(overall.aspect) - {"mean"})
    slices_tab, errors_tab = st.tabs(
        ["Where it fails (slices)", "What it gets wrong (predictions)"]
    )

    with slices_tab:
        models = st.multiselect(
            "Models",
            all_models,
            default=[m for m in ("DeepAffinity", "MCV", "PMCV") if m in all_models] or all_models,
        )
        if not models:
            st.stop()
        st.subheader("Overall")
        wide = overall[overall.model.isin(models)].pivot_table(
            index="aspect", columns="model", values="f1"
        )[models]
        st.dataframe(
            wide.style.format("{:.3f}").highlight_max(axis=1, color="#cfe8cf"), width="stretch"
        )
        if "compare" in rep:
            c = rep["compare"]
            st.metric(
                f"{c['model']}: difference in mean F1 vs `{Path(c['with']).name}`",
                f"{c['delta']:+.4f}",
                help="Paired bootstrap over users on the same eval rows (da-analyze compare=).",
            )
            st.caption(
                f"95% CI [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] · {c['n_users']:,} users · "
                f"{c['n_boot']:,} resamples · P(delta <= 0) = {c['p_le_0']:.3f}"
            )
        aspect = st.radio("Aspect", ["mean", *ea_aspects], horizontal=True)
        orders = {
            "history": HISTORY_LABELS,
            "repeat": ["repeat", "new"],
            "category_support": SUPPORT_LABELS,
        }
        for by, title in SLICES:
            if by not in rep:
                continue
            t = pd.DataFrame(rep[by])
            t = t[t.model.isin(models) & (t.aspect == aspect)]
            st.subheader(title)
            left, right = st.columns([3, 1])
            left.altair_chart(slice_chart(t, by, orders[by], models), width="stretch")
            n = t[t.model == models[0]].set_index(by).n.reindex(orders[by]).fillna(0).astype(int)
            sizes = pd.DataFrame({"targets": n, "share": n / max(n.sum(), 1)})
            right.dataframe(sizes.style.format({"share": "{:.1%}"}), width="stretch")
            with right.expander("Table"):
                st.dataframe(
                    t.pivot_table(index=by, columns="model", values="f1", observed=True)
                    .reindex(orders[by])[models]
                    .style.format("{:.3f}"),
                    width="stretch",
                )

    with errors_tab:
        pred_path = Path(rep["predictions"])
        if pred_path.is_dir():
            pred_path = pred_path / "predictions.parquet"
        if not pred_path.exists():
            st.info(f"`{pred_path}` is missing: re-run `da-evaluate` for this run.")
            st.stop()
        df = analysis_predictions(str(pred_path), rep["policy"])
        c1, c2, c3 = st.columns(3)
        model = c1.selectbox(
            "Model",
            all_models,
            index=all_models.index("DeepAffinity") if "DeepAffinity" in all_models else 0,
        )
        others = [m for m in all_models if m != model]
        base = c2.selectbox("Baseline", others, index=others.index("MCV") if "MCV" in others else 0)
        asp = c3.selectbox("Aspect", ea_aspects)
        m = df[(df.model == model) & (df.aspect == asp)].reset_index(drop=True)
        b = df[(df.model == base) & (df.aspect == asp)].reset_index(drop=True)
        if len(m) != len(b) or not (m[KEYS].to_numpy() == b[KEYS].to_numpy()).all():
            st.error("Model and baseline were not scored on the same rows.")
            st.stop()
        m["outcome"], m["baseline_pred"], m["baseline_outcome"] = outcome(m), b.pred, outcome(b)
        m["leaf"] = m.category.map(leaf)

        shares = m.outcome.value_counts(normalize=True)
        cols = st.columns(4)
        cols[0].metric("Targets", f"{len(m):,}")
        for col, o in zip(cols[1:], ["correct", "wrong", "abstained"], strict=True):
            col.metric(o.capitalize(), f"{shares.get(o, 0):.1%}")

        st.subheader(f"{model} vs {base}")
        st.caption("Rows: the model's outcome. Columns: the baseline's outcome on the same target.")
        st.dataframe(
            pd.crosstab(m.outcome, m.baseline_outcome, margins=True, margins_name="total"),
            width="stretch",
        )

        wrong = m[m.outcome == "wrong"]
        left, right = st.columns(2)
        with left:
            st.subheader("Most frequent mistakes")
            pairs = (
                wrong.groupby(["gold", "pred"])
                .size()
                .rename("count")
                .reset_index()
                .sort_values("count", ascending=False)
                .head(30)
            )
            pairs["share of errors"] = pairs["count"] / max(len(wrong), 1)
            st.dataframe(
                pairs.style.format({"share of errors": "{:.1%}"}), width="stretch", hide_index=True
            )
        with right:
            st.subheader("Over-predicted values")
            st.caption("How often a value is predicted vs how often it is the gold value.")
            made = m[m.outcome != "abstained"]
            freq = (
                pd.DataFrame({"predicted": made.pred.value_counts(), "gold": m.gold.value_counts()})
                .fillna(0)
                .astype(int)
            )
            freq["predicted / gold"] = freq.predicted / freq.gold.clip(lower=1)
            freq["precision"] = made[made.outcome == "correct"].pred.value_counts().reindex(
                freq.index
            ).fillna(0) / freq.predicted.clip(lower=1)
            st.dataframe(
                freq.sort_values("predicted", ascending=False)
                .head(30)
                .style.format({"predicted / gold": "{:.1f}", "precision": "{:.1%}"}),
                width="stretch",
            )

        st.subheader("Categories where the model trails the baseline most")
        min_n = st.slider("Minimum targets per category", 10, 500, 50, step=10)
        per_cat = (
            m.assign(model_hit=m.outcome == "correct", baseline_hit=m.baseline_outcome == "correct")
            .groupby("category")
            .agg(
                targets=("gold", "size"),
                model_hit=("model_hit", "mean"),
                baseline_hit=("baseline_hit", "mean"),
            )
        )
        per_cat = per_cat[per_cat.targets >= min_n]
        per_cat["difference"] = per_cat.model_hit - per_cat.baseline_hit
        st.dataframe(
            per_cat.sort_values("difference")
            .head(30)
            .style.format(
                {"model_hit": "{:.1%}", "baseline_hit": "{:.1%}", "difference": "{:+.1%}"}
            ),
            width="stretch",
        )
        st.caption("Hit rate = share of targets predicted exactly right (recall).")

        st.subheader("Examples")
        kinds = {
            f"{model} wrong, {base} right": (m.outcome != "correct")
            & (m.baseline_outcome == "correct"),
            "both wrong": (m.outcome != "correct") & (m.baseline_outcome != "correct"),
            f"{model} right, {base} wrong": (m.outcome == "correct")
            & (m.baseline_outcome != "correct"),
        }
        kind = st.radio("Show", list(kinds), horizontal=True)
        pool = m[kinds[kind]]
        st.caption(f"{len(pool):,} targets of this kind; showing a random 200.")
        sample = pool.sample(min(200, len(pool)), random_state=0) if len(pool) else pool
        shown = sample[
            ["user_id", "cutoff_ts", "leaf", "gold", "pred", "baseline_pred", "n_history"]
        ].rename(columns={"pred": f"{model}", "baseline_pred": f"{base}"})
        shown.insert(2, "cutoff (UTC)", shown.pop("cutoff_ts").map(fmt_ts))
        sel = st.dataframe(
            shown, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row"
        )
        rows = sel.selection.rows if sel is not None else []
        if not rows:
            st.caption("Select a row to see that user's purchase history.")
        else:
            ex = sample.iloc[rows[0]]
            run_cfg_path = config_for_run(run) or cfg_path
            run_cfg = load_config(run_cfg_path)
            events_path = Layout.from_cfg(run_cfg).events
            if not events_path.exists():
                st.info(f"`{events_path}` is missing (data of `{run_cfg_path}`).")
            else:
                records = user_events(str(events_path), ex.user_id)
                hist = history_frame(records, list(run_cfg.data.aspects), int(ex.cutoff_ts))
                st.markdown(
                    f"**{ex.user_id}** · target category `{ex.category}` · gold {asp} "
                    f"**{ex.gold}** · {model} **{ex.pred}** · {base} **{ex.baseline_pred}**"
                )

                def mark(row):
                    hit = str(row.get(asp, "")).strip().lower() == str(ex.gold).lower()
                    return ["background-color: #cfe8cf" if hit else "" for _ in row]

                st.dataframe(hist.style.apply(mark, axis=1), width="stretch", hide_index=True)
                st.caption(
                    f"Data: `{run_cfg_path}`. Rows with part = future are at or after the cutoff "
                    f"(the targets come from there). Green: the {asp} equals the gold value "
                    "(raw text compared, so normalised variants are not marked)."
                )

# ----------------------------------------------------------------------------- models
elif page == "Models":
    name = registry.registry_name(cfg)
    st.header(f"Model registry: {name}")
    versions = model_versions(uri, name)
    if versions.empty:
        st.info(f"No registered versions yet. `da-train {cfg_path}` registers one.")
        st.stop()
    for alias in ("champion", "challenger"):
        hit = versions[versions.aliases.str.contains(alias)]
        if not hit.empty:
            st.markdown(f"**{alias}**: version {hit.version.iloc[0]} (`models:/{name}@{alias}`)")
    st.dataframe(versions, width="stretch", hide_index=True)
    st.caption(f"Serve one: `mlflow models serve -m models:/{name}@champion --env-manager local`")

# ----------------------------------------------------------------------------- data
elif page == "Data":
    st.header("Preprocessed data")
    stage_dirs = {"common": layout.common, "train": layout.train, "eval": layout.eval_root}
    if layout.eval_set:
        st.caption(f"Frozen eval set `{layout.eval_set}`: `{layout.eval_root}`")
    for stage, stage_dir in stage_dirs.items():
        man = read_json(stage_dir / "manifest.json")
        with st.expander(
            f"{stage}: " + ("missing" if man is None else man.get("created", "")),
            expanded=stage in ("common", "train"),
        ):
            if man:
                st.json(man)
    pol = [p.parent.name for p in sorted(layout.eval_root.glob("*/examples.parquet"))]
    rows = []
    for name in pol:
        man = read_json(layout.eval_dir(name) / "manifest.json") or {}
        s = man.get("stats", {})
        rows.append(
            {
                "policy": name,
                **{k: v for k, v in s.items() if not isinstance(v, dict)},
                **{f"n_{a}": n for a, n in s.get("per_aspect", {}).items()},
            }
        )
    if rows:
        st.subheader("Evaluation sets")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    labels = read_json(layout.labels)
    if labels:
        st.subheader("Label vocabularies (first 50 per aspect)")
        cols = st.columns(len(aspects))
        for c, a in zip(cols, aspects, strict=True):
            vals = labels.get("aspects", {}).get(a, [])
            c.markdown(f"**{a}** ({len(vals)})")
            c.dataframe(pd.DataFrame({a: vals[:50]}), hide_index=True, height=300)

# ----------------------------------------------------------------------------- playground
elif page == "Playground":
    import io

    import numpy as np
    import torch

    from deepaffinity.features import UNK
    from deepaffinity.features.encoding import encode_history
    from deepaffinity.preprocess.split import FAR_FUTURE

    st.header("Playground: run the model on one sample")
    ckpts = checkpoints()
    if not ckpts:
        st.info("No checkpoint found under checkpoints/ or outputs/. Train one first.")
        st.stop()
    ckpt = st.selectbox("Checkpoint", ckpts)
    pred = load_predictor(ckpt)
    model_aspects = list(pred.labels.aspect_names)

    src = st.radio("Sample", ["eval (test) user", "train user", "write my own"], horizontal=True)
    records, cutoff, uid, gold = [], None, "custom", pd.DataFrame()
    if src == "write my own":
        records = [
            {
                "ts": 1500000000,
                "event_type": "purchase",
                "text": "Levi's 511 slim fit jeans",
                "category": "Clothing, Shoes & Jewelry > Men > Clothing > Jeans",
                "aspects": {"brand": "Levi's", "size": "32W x 32L", "color": "dark blue"},
            },
            {
                "ts": 1503000000,
                "event_type": "purchase",
                "text": "Nike Revolution running shoe",
                "category": "Clothing, Shoes & Jewelry > Men > Shoes > Athletic > Running",
                "aspects": {"brand": "Nike", "size": "10", "color": "black"},
            },
        ]
    else:
        eval_path = layout.eval_root / "users.parquet"
        if src == "train user":
            if not layout.shards.exists():
                st.info("Run da-preprocess-train for this config first.")
                st.stop()
            pool = user_ids(str(layout.shards))
        else:
            if not eval_path.exists():
                st.info("Run da-preprocess-eval for this config first.")
                st.stop()
            eval_users = pd.read_parquet(eval_path)
            pool = eval_users.user_id.tolist()
        c1, c2 = st.columns([1, 2])
        seed = c1.number_input("Sample seed", 0, 10_000, 0)
        sample = pd.Series(pool).sample(min(50, len(pool)), random_state=int(seed)).tolist()
        uid = c2.text_input("User id (blank = pick below)").strip() or st.selectbox(
            f"User ({len(pool):,} in pool)", sample
        )
        records = user_events(str(layout.events), uid)
        if src == "train user":
            limit = SplitSpec.from_cfg(cfg).train_limit_ts
            cutoff = None if limit >= FAR_FUTURE else limit
        else:
            cutoff = int(eval_users.set_index("user_id").cutoff_ts[uid])
            pols = [p.name for p in map(TargetPolicy.from_cfg, cfg.preprocess.eval_policies)]
            pname = st.selectbox("Gold targets from policy", pols)
            ex_path = layout.eval_dir(pname) / "examples.parquet"
            if ex_path.exists():
                gold = pd.read_parquet(ex_path, filters=[("user_id", "==", uid)])
        if cutoff is not None:
            future = [r for r in records if r["ts"] >= cutoff]
            records = [r for r in records if r["ts"] < cutoff]
            st.caption(
                f"Cutoff {fmt_ts(cutoff)}: {len(records)} events in the history, "
                f"{len(future)} later events hidden from the model."
            )

    st.subheader("History (editable: change, add or delete rows, then the model re-runs)")
    table = pd.DataFrame(
        [
            {
                "ts": r["ts"],
                "date (UTC)": fmt_ts(r["ts"]),
                "title": r["text"],
                "category": r["category"],
                **{a: r["aspects"].get(a, "") for a in model_aspects},
            }
            for r in records
        ]
    )
    if table.empty:
        table = pd.DataFrame(columns=["ts", "date (UTC)", "title", "category", *model_aspects])
    edited = st.data_editor(
        table,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key=f"editor-{ckpt}-{src}-{uid}-{cutoff}",
        column_config={
            "ts": st.column_config.NumberColumn("ts (unix s)", format="%d"),
            "date (UTC)": st.column_config.TextColumn(disabled=True),
        },
    )
    hist = [
        {
            "ts": int(r["ts"]),
            "event_type": "purchase",
            "text": str(r["title"] or ""),
            "category": str(r["category"] or ""),
            "aspects": {a: str(r[a]) for a in model_aspects if r.get(a) and str(r[a]) != "nan"},
        }
        for r in edited.to_dict("records")
        if pd.notna(r.get("ts")) and (r.get("title") or r.get("category"))
    ]
    if not hist:
        st.warning("The history is empty: add at least one row.")
        st.stop()

    cats = list(
        dict.fromkeys([*gold.get("category", pd.Series(dtype=str)).tolist(), hist[-1]["category"]])
    )
    c1, c2 = st.columns([3, 1])
    category = c1.selectbox("Target category (what the user shops for next)", cats + ["(type)"])
    if category == "(type)":
        category = c1.text_input("Category path", hist[-1]["category"])
    top_k = c2.slider("Top-k", 1, 30, 10)

    # ---- one forward pass: embeddings at every [CLS], heads on the last one
    events = pred.prepare(hist)
    enc = encode_history(events, pred.tok, pred.fmt)
    with torch.no_grad():
        ids = torch.tensor([enc.input_ids], device=pred.device)
        pos = torch.tensor([enc.cls_positions], device=pred.device)
        embs = pred.model.affinity_embeddings(ids, torch.ones_like(ids), pos)[0].float()
        probs = pred.score_embedding(embs[-1], category)
        cat_id = pred.labels.category_id(category)
        cats_t = torch.full((1, embs.size(0), len(model_aspects)), cat_id, device=embs.device)
        per_pos = pred.model.head_logits(embs.unsqueeze(0), cats_t)
    E = embs.cpu().numpy()
    used = events[enc.first_event :]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Events used", f"{len(used)} of {len(events)}")
    m2.metric("Tokens", f"{len(enc.input_ids)} / {pred.fmt.max_length}")
    m3.metric("Embedding size", E.shape[1])
    m4.metric("Category id", cat_id if cat_id else "0 (unknown)")
    if cat_id == 0:
        st.warning("This category is not in the training label space: the head sees 'unknown'.")

    tab_ans, tab_emb, tab_steps, tab_input = st.tabs(
        ["Answers and probabilities", "Embeddings", "Prediction after each event", "Model input"]
    )

    with tab_ans:
        golds = {}
        for r in gold.itertuples() if not gold.empty else []:
            if r.category == category:
                golds.setdefault(r.aspect, r.gold)
        summary = []
        for a in model_aspects:
            vocab, p = pred.labels.aspects[a], probs[a]
            unk = vocab.unk_id
            known = p.clone()
            if unk is not None and p.numel() > 1:
                known[unk] = -1.0
            best, top = int(known.argmax()), int(p.argmax())
            g = golds.get(a)
            order = p.argsort(descending=True).tolist()
            summary.append(
                {
                    "aspect": a,
                    "final answer": vocab.decode(best),
                    "p(final)": float(p[best]),
                    "abstaining answer": vocab.decode(top),
                    "p(<unk>)": float(p[unk]) if unk is not None else None,
                    "gold": g or "",
                    "gold rank": (order.index(vocab.encode(g)) + 1) if g and g != UNK else None,
                    "correct": (g == vocab.decode(best)) if g else None,
                }
            )
        st.dataframe(
            pd.DataFrame(summary),
            hide_index=True,
            width="stretch",
            column_config={
                "p(final)": st.column_config.NumberColumn(format="%.3f"),
                "p(<unk>)": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        if not golds and not gold.empty:
            st.caption(
                "Gold values exist for this user, but for other categories: pick one of "
                "the categories listed above to compare."
            )
        cols = st.columns(len(model_aspects))
        for c, a in zip(cols, model_aspects, strict=True):
            vocab, p = pred.labels.aspects[a], probs[a]
            vals, idx = p.topk(min(top_k, p.numel()))
            df = pd.DataFrame(
                {"value": [vocab.decode(i) for i in idx.tolist()], "probability": vals.tolist()}
            )
            df["gold"] = df.value == golds.get(a)
            c.markdown(f"**{a}** ({len(vocab):,} values)")
            c.dataframe(
                df,
                hide_index=True,
                width="stretch",
                column_config={
                    "probability": st.column_config.ProgressColumn(
                        format="%.3f", min_value=0.0, max_value=1.0
                    )
                },
            )

    with tab_emb:
        st.markdown(
            "**Affinity embedding** (hidden state at the last `[CLS]`; what production "
            "caches per user)"
        )
        st.line_chart(pd.DataFrame({"value": E[-1]}), x_label="dimension", y_label="value")
        last = E[-1] / (np.linalg.norm(E[-1]) + 1e-9)
        normed = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        prev = [None] + [float(normed[i] @ normed[i - 1]) for i in range(1, len(E))]
        st.markdown("**Embedding after each event**")
        st.dataframe(
            pd.DataFrame(
                {
                    "#": range(enc.first_event, enc.first_event + len(used)),
                    "date (UTC)": [fmt_ts(e.ts) for e in used],
                    "title": [e.text for e in used],
                    "norm": np.linalg.norm(E, axis=1).round(2),
                    "cosine to final": (normed @ last).round(3),
                    "cosine to previous": [None if x is None else round(x, 3) for x in prev],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if len(E) >= 3:
            centred = E - E.mean(0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            xy = centred @ vt[:2].T
            st.markdown(
                "**Trajectory** (first two principal components of this user's "
                "embeddings; the number is the event index)"
            )
            st.scatter_chart(
                pd.DataFrame(
                    {"pc1": xy[:, 0], "pc2": xy[:, 1], "event": [str(i) for i in range(len(E))]}
                ),
                x="pc1",
                y="pc2",
                color="event",
            )
        buf = io.BytesIO()
        np.save(buf, E)
        st.download_button(
            "Download all embeddings (.npy, events x dims)",
            buf.getvalue(),
            file_name=f"embeddings-{uid}.npy",
        )
        st.download_button(
            "Download final embedding (.csv)",
            pd.DataFrame({"value": E[-1]}).to_csv(index_label="dim"),
            file_name=f"embedding-{uid}.csv",
        )

    with tab_steps:
        st.caption(
            "Top known value after each event, all scored for the category above. "
            "Shows how the prediction changes as history accumulates."
        )
        rows = []
        for k, e in enumerate(used):
            row = {"#": enc.first_event + k, "title": e.text}
            for a in model_aspects:
                p = per_pos[a][0, k].float().softmax(-1)
                unk = pred.labels.aspects[a].unk_id
                if unk is not None and p.numel() > 1:
                    p[unk] = -1.0
                i = int(p.argmax())
                row[a] = f"{pred.labels.aspects[a].decode(i)} ({float(p[i]):.2f})"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with tab_input:
        st.caption("Exactly what the model reads (after cleaning, formatting and truncation).")
        st.code(pred.tok.decode(enc.input_ids), language=None, wrap_lines=True)
        st.caption(f"{len(enc.input_ids)} tokens; [CLS] positions: {enc.cls_positions}")

# ----------------------------------------------------------------------------- users
else:
    st.header("User histories")
    if not layout.events.exists():
        st.info(f"`{layout.events}` is missing. Run `da-preprocess-common {cfg_path}`.")
        st.stop()
    split = SplitSpec.from_cfg(cfg)
    which = st.radio("Users", ["eval (test)", "train"], horizontal=True)
    if which == "train":
        if not layout.shards.exists():
            st.info("Run da-preprocess-train first.")
            st.stop()
        pool = user_ids(str(layout.shards))
    else:
        users_path = layout.eval_root / "users.parquet"
        if not users_path.exists():
            st.info("Run da-preprocess-eval first.")
            st.stop()
        eval_users = pd.read_parquet(users_path)
        pool = eval_users.user_id.tolist()
    c1, c2, c3 = st.columns([1, 1, 2])
    n = c1.number_input("Sample size", 1, 200, 20)
    seed = c2.number_input("Seed", 0, 10_000, 0)
    sample = pd.Series(pool).sample(min(int(n), len(pool)), random_state=int(seed)).tolist()
    typed = c3.text_input("…or paste a user id")
    uid = typed.strip() or st.selectbox(f"User ({len(pool):,} in pool)", sample)

    records = user_events(str(layout.events), uid)
    if not records:
        st.warning("No events for this user.")
        st.stop()

    ckpts = checkpoints()
    ckpt = st.sidebar.selectbox("Checkpoint for predictions", ["(none)"] + ckpts)
    pred = None if ckpt == "(none)" else load_predictor(ckpt)
    top_k = st.sidebar.slider("Top-k", 1, 10, 5)

    if which == "train":
        limit = split.train_limit_ts
        policy = TargetPolicy.from_cfg(cfg.preprocess.train_policy)
        st.caption(
            f"Training history = events before {fmt_ts(limit) or 'the end'}; "
            f"policy `{policy.name}`. Each row's [CLS] is trained to predict the "
            "aspects of the target purchase shown on the right."
        )
        hist = history_frame(records, aspects, limit if limit < 2**62 else None)
        events = to_events(records)
        tg = training_targets(events, aspects, policy, limit)
        tgt = pd.DataFrame([t.__dict__ for t in tg])
        if not tgt.empty:
            tgt["value"] = tgt.aspect + "=" + tgt.value
            wide = tgt.groupby("event_index").agg(
                target_time=("ts", lambda s: fmt_ts(s.iloc[0])),
                target_category=("category", "first"),
                targets=("value", lambda s: ", ".join(s)),
            )
            hist = hist.join(wide, on="#")
        st.dataframe(hist, width="stretch", hide_index=True)
        if pred is not None:
            k = st.slider("Predict after event #", 0, len(records) - 1, len(records) - 1)
            cat = st.text_input("For category", records[k]["category"])
            out = pred.predict_proba(records[: k + 1], category=cat, top_k=top_k)
            cols = st.columns(len(out))
            for c, (a, vals) in zip(cols, out.items(), strict=True):
                c.markdown(f"**{a}**")
                c.dataframe(pd.DataFrame(vals, columns=["value", "p"]), hide_index=True)
    else:
        cutoff = int(eval_users.set_index("user_id").cutoff_ts[uid])
        st.caption(f"Cutoff {fmt_ts(cutoff)}: the model sees only the 'history' rows.")
        st.dataframe(history_frame(records, aspects, cutoff), width="stretch", hide_index=True)
        pols = [p.name for p in map(TargetPolicy.from_cfg, cfg.preprocess.eval_policies)]
        pname = st.selectbox("Target policy", pols)
        ex_path = layout.eval_dir(pname) / "examples.parquet"
        ex = (
            pd.read_parquet(ex_path, filters=[("user_id", "==", uid)])
            if ex_path.exists()
            else pd.DataFrame()
        )
        if ex.empty:
            st.info("No targets for this user under this policy (no purchase in the window).")
        else:
            ex = ex.assign(target_time=ex.target_ts.map(fmt_ts))[
                ["aspect", "category", "gold", "target_time"]
            ]
            if pred is not None:
                hist = [r for r in records if r["ts"] < cutoff]
                tops, hits = [], []
                for a, c, g in zip(ex.aspect, ex.category, ex.gold, strict=True):
                    vals = pred.predict_proba(hist, category=c, aspects=[a], top_k=top_k)[a]
                    names = [v for v, _ in vals]
                    tops.append(", ".join(f"{v} ({p:.2f})" for v, p in vals))
                    hits.append(names.index(g) + 1 if g in names else None)
                ex["prediction (top-k)"] = tops
                ex["gold rank"] = hits
                ex["top-1 correct"] = [h == 1 for h in hits]
            st.dataframe(ex, width="stretch", hide_index=True)
