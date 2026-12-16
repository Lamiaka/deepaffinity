"""Error analysis of an evaluation: where a model wins or loses, and whether a difference is real.

    da-analyze configs/x.yaml [predictions=<dir or file>] [compare=<dir or file>] [policy=...]

Reads the predictions.parquet that da-evaluate writes (one row per prediction) and reports,
per model and aspect, the same micro-F1 as da-evaluate (gold <unk> excluded, predicted <unk> =
abstention) broken down by

- history: how many events the user had before the cutoff (1, 2, 3-4, 5-8, 9+);
- repeat: whether the gold value is one the user bought before (same aspect, any category);
- category_support: how many training purchases share the target's exact category path
  (<10, 10-99, 100+). On Amazon 2018 many paths end in product bullet points, which makes the
  deepest level an item identifier; MCV then looks the item up rather than predicting.

With compare=, a paired bootstrap over users gives a 95% interval for the difference in mean
F1 between this model and the compared one. On the same eval set the rows match exactly. Across
data versions (e.g. both scored on one frozen eval set, preprocess.eval_set, each with its own
preprocessing), rows are matched on user, cutoff, aspect and gold value (category text may
differ); unmatched rows are dropped and counted. Results go to
outputs/analysis/[<eval_set>/]<run_name>/analysis.json and are printed as tables.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import UNK, LabelSpace
from ..preprocess.layout import Layout

HISTORY_BINS = [0, 1, 2, 4, 8, np.inf]
HISTORY_LABELS = ["1", "2", "3-4", "5-8", "9+"]
SUPPORT_BINS = [-1, 9, 99, np.inf]
SUPPORT_LABELS = ["<10", "10-99", "100+"]
KEYS = ["user_id", "cutoff_ts", "aspect", "category", "gold"]


def read_predictions(path: str | Path, policy: str | None = None) -> pd.DataFrame:
    """predictions.parquet (or the eval output dir holding it), one policy, gold <unk> dropped."""
    path = Path(path)
    if path.is_dir():
        path = path / "predictions.parquet"
    df = pd.read_parquet(path)
    if policy is not None:
        if policy not in set(df.policy):
            raise ValueError(f"policy {policy!r} not in {path}: {sorted(set(df.policy))}")
        df = df[df.policy == policy]
    return df[df.gold != UNK].reset_index(drop=True)


def _counts(df: pd.DataFrame) -> pd.DataFrame:
    made = df.pred.notna() & (df.pred != UNK)
    return df.assign(correct=(made & (df.pred == df.gold)).astype(int), made=made.astype(int))


def _f1(correct, made, total):
    p = np.divide(correct, made, out=np.zeros_like(correct, dtype=float), where=made > 0)
    r = np.divide(correct, total, out=np.zeros_like(correct, dtype=float), where=total > 0)
    s = p + r
    return np.divide(2 * p * r, s, out=np.zeros_like(s, dtype=float), where=s > 0)


def f1_table(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Micro-F1 per (by..., model, aspect) plus a 'mean' aspect, with n = number of targets."""
    by = list(by or [])
    g = _counts(df).groupby([*by, "model", "aspect"], observed=True)
    t = g.agg(correct=("correct", "sum"), made=("made", "sum"), n=("gold", "size")).reset_index()
    t["f1"] = _f1(t.correct.to_numpy(), t.made.to_numpy(), t.n.to_numpy())
    mean = t.groupby([*by, "model"], observed=True).agg(f1=("f1", "mean"), n=("n", "sum"))
    mean = mean.reset_index().assign(aspect="mean")
    return pd.concat([t[[*by, "model", "aspect", "f1", "n"]], mean], ignore_index=True)


def add_context(
    df: pd.DataFrame, histories: dict, labels: LabelSpace, support: Counter
) -> pd.DataFrame:
    """Adds history / repeat / category_support columns (see module doc)."""
    past: dict[tuple[str, int], dict[str, set]] = {}
    for uid, cutoff in df[["user_id", "cutoff_ts"]].drop_duplicates().itertuples(index=False):
        seen: dict[str, set] = {}
        for e in histories.get(uid, []):
            if e.ts >= cutoff or not e.is_purchase:
                continue
            for a, v in e.aspects.items():
                if a in labels.aspects:
                    seen.setdefault(a, set()).add(labels.aspects[a].canonical(v))
        past[(uid, int(cutoff))] = seen
    repeat = [
        g in past[(u, int(c))].get(a, ())
        for u, c, a, g in zip(df.user_id, df.cutoff_ts, df.aspect, df.gold, strict=True)
    ]
    return df.assign(
        history=pd.cut(df.n_history, HISTORY_BINS, labels=HISTORY_LABELS),
        repeat=np.where(repeat, "repeat", "new"),
        category_support=pd.cut(
            df.category.map(lambda c: support.get(c, 0)), SUPPORT_BINS, labels=SUPPORT_LABELS
        ),
    )


def category_support(train_histories) -> Counter:
    """Training purchases per exact category path."""
    return Counter(e.category for h in train_histories for e in h if e.is_purchase)


def _user_counts(df: pd.DataFrame, users: pd.Index) -> dict[str, tuple[np.ndarray, ...]]:
    """Per aspect: (correct, made, total) summed per user, aligned to `users`."""
    c = _counts(df)
    idx = users.get_indexer(c.user_id)
    out = {}
    for a in sorted(c.aspect.unique()):
        m = (c.aspect == a).to_numpy()
        out[a] = tuple(
            np.bincount(idx[m], weights=w, minlength=len(users))
            for w in (c.correct.to_numpy()[m], c.made.to_numpy()[m], np.ones(m.sum()))
        )
    return out


def paired_bootstrap(
    a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """95% interval of mean-F1(a) - mean-F1(b), resampling users (one model each, same rows)."""
    if len(a) != len(b) or not (a[KEYS].to_numpy() == b[KEYS].to_numpy()).all():
        raise ValueError("paired bootstrap needs both models scored on the same eval rows")
    users = pd.Index(a.user_id.unique())
    ca, cb = _user_counts(a, users), _user_counts(b, users)

    def f1s(counts, w):
        return np.array([_f1(*(np.array([w @ x]) for x in counts[k]))[0] for k in counts])

    ones = np.ones(len(users))
    delta = float(f1s(ca, ones).mean() - f1s(cb, ones).mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        draws[i] = f1s(ca, w).mean() - f1s(cb, w).mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "delta": delta,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_le_0": float((draws <= 0).mean()),
        "n_users": len(users),
        "n_boot": n_boot,
    }


def match_rows(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Same targets in two prediction frames (one model each) from different data versions:
    join on user, cutoff, aspect, gold and the target's rank within them; a's category is kept
    on both so the pair passes paired_bootstrap's row check."""
    keys = ["user_id", "cutoff_ts", "aspect", "gold"]
    a = a.assign(_k=a.groupby(keys).cumcount())
    b = b.assign(_k=b.groupby(keys).cumcount())
    m = a.reset_index(drop=True).merge(
        b.drop(columns=["category"]), on=[*keys, "_k"], suffixes=("", "_b")
    )
    left = m[a.columns.drop("_k")]
    right = left.assign(**{c: m[f"{c}_b"] for c in b.columns if f"{c}_b" in m.columns})
    info = {"matched_rows": len(m), "rows_this": len(a), "rows_compared": len(b)}
    return left.reset_index(drop=True), right[left.columns].reset_index(drop=True), info


def _wide(t: pd.DataFrame, by: str) -> pd.DataFrame:
    return t.pivot_table(index=["aspect", by], columns="model", values="f1", observed=True)


def analyze(
    cfg, predictions: str | Path, compare: str | Path | None = None, policy: str | None = None
) -> tuple[dict, pd.DataFrame]:
    """(report, predictions with context columns)."""
    from ..preprocess.common import load_histories
    from ..preprocess.split import SplitSpec

    policy = policy or cfg.gate.policy
    df = read_predictions(predictions, policy)
    layout = Layout.from_cfg(cfg)
    labels = LabelSpace.load(layout.labels)
    histories = load_histories(layout.events)
    split = SplitSpec.from_cfg(cfg)
    limit = split.train_limit_ts
    train = ([e for e in histories[u] if e.ts < limit] for u in split.train_users(histories))
    df = add_context(df, histories, labels, category_support(train))

    out: dict = {"policy": policy, "predictions": str(predictions), "overall": {}}
    out["overall"] = f1_table(df).to_dict("records")
    shares = df[df.model == df.model.iloc[0]]
    for by in ["history", "repeat", "category_support"]:
        out[by] = f1_table(df, [by]).to_dict("records")
        out[f"{by}_share"] = (
            shares.groupby("aspect")[by].value_counts(normalize=True).round(4).to_dict()
        )
        out[f"{by}_share"] = {f"{a}/{k}": v for (a, k), v in out[f"{by}_share"].items()}
    if compare is not None:
        other = read_predictions(compare, policy)
        model = cfg.gate.model
        mine = df[df.model == model].reset_index(drop=True)[other.columns]
        theirs = other[other.model == model].reset_index(drop=True)
        same = len(mine) == len(theirs) and (mine[KEYS].to_numpy() == theirs[KEYS].to_numpy()).all()
        info = {"matched_rows": len(mine), "rows_this": len(mine), "rows_compared": len(theirs)}
        if not same:
            mine, theirs, info = match_rows(mine, theirs)
            if not len(mine):
                raise ValueError(f"no common targets with {compare}: different eval users?")
        out["compare"] = {
            "with": str(compare),
            "model": model,
            "exact_rows": bool(same),
            **info,
            **paired_bootstrap(mine, theirs),
        }
    return out, df


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    from ..config import load_config

    cfg = load_config(argv[0], argv[1:])
    preds = cfg.get("predictions") or cfg.eval.output_dir
    res, df = analyze(cfg, preds, cfg.get("compare"), cfg.get("policy"))
    eval_set = (cfg.get("preprocess") or {}).get("eval_set")
    default = Path("outputs/analysis", *([eval_set] if eval_set else []), cfg.run_name)
    out = Path(cfg.get("analysis_dir") or default)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    pd.set_option("display.width", 160)
    print(f"policy {res['policy']}, predictions {preds}\n")
    print(f1_table(df).pivot(index="aspect", columns="model", values="f1").round(3), "\n")
    for by in ["history", "repeat", "category_support"]:
        t = f1_table(df, [by])
        w = _wide(t, by).round(3)
        w["n"] = t[t.model == t.model.iloc[0]].set_index(["aspect", by]).n
        print(f"--- by {by}\n{w}\n")
    if "compare" in res:
        c = res["compare"]
        print(
            f"{c['model']} vs {c['with']}: delta mean F1 {c['delta']:+.4f}, 95% CI "
            f"[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] ({c['n_users']} users, "
            f"{c['n_boot']} resamples)"
        )
        if not c["exact_rows"]:
            print(
                f"  rows matched across data versions: {c['matched_rows']} of "
                f"{c['rows_this']} (this) / {c['rows_compared']} (compared)"
            )
    print(f"-> {out / 'analysis.json'}")


if __name__ == "__main__":
    main()
