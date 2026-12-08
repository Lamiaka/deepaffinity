"""Micro-F1 per aspect, as reported in the paper's Tables 1 and 2.

A model may abstain (prediction None). Precision counts predictions made, recall counts all
targets, so micro-F1 equals accuracy when the model always predicts.

"<unk>" handling: predicting <unk> is an abstention ("none of the values I know"). The main
`f1` is computed on gold values inside the training vocabulary (comparable to the paper,
which drops rare values); `gold_unk_rate` reports how many targets fell outside it, and
`f1_incl_unk` counts those targets too (always missed, since <unk> is an abstention).
"""

from __future__ import annotations

from collections.abc import Sequence

from ..features import UNK


def micro_f1(preds: Sequence[str | None], golds: Sequence[str]) -> dict[str, float]:
    assert len(preds) == len(golds)
    preds = [None if p == UNK else p for p in preds]
    made = sum(p is not None for p in preds)
    correct = sum(p is not None and p == g for p, g in zip(preds, golds, strict=True))
    precision = correct / made if made else 0.0
    recall = correct / len(golds) if golds else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n": len(golds)}


def report(per_aspect: dict[str, tuple[list, list]]) -> dict[str, float]:
    """{aspect: (preds, golds)} -> flat metrics with a mean F1 like the paper's 'Mean' row."""
    out: dict[str, float] = {}
    f1s, f1s_all = [], []
    for a, (p, g) in per_aspect.items():
        known = [(pi, gi) for pi, gi in zip(p, g, strict=True) if gi != UNK]
        m = micro_f1([x for x, _ in known], [y for _, y in known])
        m_all = micro_f1(p, g)
        out[f"{a}/f1"] = m["f1"]
        out[f"{a}/precision"] = m["precision"]
        out[f"{a}/recall"] = m["recall"]
        out[f"{a}/n"] = m["n"]
        out[f"{a}/gold_unk_rate"] = 1 - len(known) / len(g) if g else 0.0
        out[f"{a}/f1_incl_unk"] = m_all["f1"]
        if known:
            f1s.append(m["f1"])
        if g:
            f1s_all.append(m_all["f1"])
    out["mean/f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    out["mean/f1_incl_unk"] = sum(f1s_all) / len(f1s_all) if f1s_all else 0.0
    return out
