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


# ----------------------------------------------------------------------------- sidebar
configs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("*.yaml"))
preferred = "configs/fashion_5core.yaml"
default = configs.index(preferred) if preferred in configs else 0
cfg_path = st.sidebar.selectbox("Config", configs, index=default)
cfg = load_config(cfg_path)
layout = Layout.from_cfg(cfg)
aspects = list(cfg.data.aspects)
st.sidebar.caption(f"Data: `{layout.root}`  \nRun name: `{cfg.run_name}`")
page = st.sidebar.radio("Page", ["Training", "Evaluation", "Models", "Data", "Users", "Playground"])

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
    for stage in ["common", "train", "eval"]:
        man = read_json(layout.root / stage / "manifest.json")
        with st.expander(
            f"{stage}: " + ("missing" if man is None else man.get("created", "")),
            expanded=stage in ("common", "train"),
        ):
            if man:
                st.json(man)
    pol = [p.name for p in sorted((layout.root / "eval").glob("*/")) if p.is_dir()]
    rows = []
    for name in pol:
        man = read_json(layout.root / "eval" / name / "manifest.json") or {}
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
        eval_path = layout.root / "eval" / "users.parquet"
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
        users_path = layout.root / "eval" / "users.parquet"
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
