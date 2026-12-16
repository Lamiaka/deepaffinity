import pandas as pd
import pytest
from helpers import purchase

from deepaffinity.evaluation.analysis import (
    add_context,
    category_support,
    f1_table,
    paired_bootstrap,
)
from deepaffinity.features import UNK, LabelSpace, Vocab


def rows(model, preds, golds, users=None):
    n = len(golds)
    return pd.DataFrame(
        {
            "policy": "p",
            "model": model,
            "user_id": users or [f"u{i}" for i in range(n)],
            "cutoff_ts": 10,
            "aspect": "size",
            "category": "A > B",
            "gold": golds,
            "pred": preds,
            "n_history": 1,
        }
    )


def test_f1_table_matches_micro_f1_with_abstention():
    df = rows("m", ["a", UNK, "b", "c"], ["a", "b", "b", "x"])
    t = f1_table(df).set_index("aspect")
    p, r = 2 / 3, 2 / 4
    assert t.loc["size", "f1"] == pytest.approx(2 * p * r / (p + r))
    assert t.loc["mean", "f1"] == t.loc["size", "f1"] and t.loc["mean", "n"] == 4


def test_add_context_repeat_and_support():
    labels = LabelSpace(Vocab(["A > B"]), {"size": Vocab([UNK, "m", "l"])}, "v3")
    hist = {"u0": [purchase(1, "A > B", size="M"), purchase(20, "A > B", size="L")]}
    df = rows("m", ["m", "l"], ["m", "l"], users=["u0", "u0"])
    out = add_context(df, hist, labels, category_support([hist["u0"]]))
    # only the purchase before the cutoff (ts 10) counts: M is a repeat, L is new
    assert list(out.repeat) == ["repeat", "new"]
    assert list(out.category_support.astype(str)) == ["<10", "<10"]
    assert list(out.history.astype(str)) == ["1", "1"]


def test_paired_bootstrap_sign_and_alignment():
    golds = ["a"] * 200
    good = rows("m", ["a"] * 150 + ["b"] * 50, golds)
    bad = rows("m", ["a"] * 100 + ["b"] * 100, golds)
    b = paired_bootstrap(good, bad, n_boot=300)
    assert b["delta"] == pytest.approx(0.25)
    assert 0 < b["ci95_low"] < 0.25 < b["ci95_high"]
    same = paired_bootstrap(good, good, n_boot=50)
    assert same["delta"] == 0 and same["ci95_low"] == same["ci95_high"] == 0
    with pytest.raises(ValueError):
        paired_bootstrap(good, bad.iloc[::-1].reset_index(drop=True))


def test_bootstrap_resamples_users_not_rows():
    # one user carries all the errors: user-level resampling must give a wide interval
    golds = ["a"] * 100
    users = ["u0"] * 50 + [f"u{i}" for i in range(1, 51)]
    a = rows("m", ["b"] * 50 + ["a"] * 50, golds, users)
    b = rows("m", ["a"] * 100, golds, users)
    r = paired_bootstrap(a, b, n_boot=500)
    assert r["n_users"] == 51 and r["ci95_high"] == pytest.approx(0, abs=1e-9)
    assert r["delta"] == pytest.approx(-0.5)


def test_match_rows_across_data_versions():
    from deepaffinity.evaluation.analysis import match_rows, paired_bootstrap

    def frame(cats, preds, users):
        return pd.DataFrame(
            {
                "policy": "p",
                "model": "DeepAffinity",
                "user_id": users,
                "cutoff_ts": 1,
                "aspect": "brand",
                "category": cats,
                "gold": "acme",
                "pred": preds,
                "raw": preds,
                "n_history": 2,
            }
        )

    a = frame(["A > long > path", "B"], ["acme", "x"], ["u1", "u2"])
    b = frame(["A", "B", "C"], ["x", "acme", "acme"], ["u1", "u2", "u3"])  # u3 only in b
    left, right, info = match_rows(a, b)
    assert info == {"matched_rows": 2, "rows_this": 2, "rows_compared": 3}
    assert list(right.category) == list(left.category)  # a's categories on both sides
    assert list(right.pred) == ["x", "acme"]
    assert paired_bootstrap(left, right, n_boot=10)["delta"] == 0.0
