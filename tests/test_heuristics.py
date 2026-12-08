from deepaffinity.evaluation.heuristics import MCV, MRV, PMCV
from deepaffinity.evaluation.metrics import micro_f1
from deepaffinity.features import Event


def p(ts, cat, **a):
    return Event(ts, "purchase", "x", cat, a)


def test_mcv_backs_off_to_parent_category():
    h = [
        [p(0, "Shoes > Men > Boots", size="10")],
        [p(0, "Shoes > Men > Boots", size="10")],
        [p(0, "Shoes > Women", size="7")],
    ]
    mcv = MCV().fit(h, ["size"])
    assert mcv.predict("size", "Shoes > Men > Boots") == "10"
    assert mcv.predict("size", "Shoes > Men > Sneakers") == "10"  # backs off to Shoes > Men


def test_pmcv_and_mrv_use_user_history():
    hist = [p(0, "Shoes", size="9"), p(1, "Shoes", size="9"), p(2, "Shoes", size="10")]
    mcv = MCV().fit([hist], ["size"])
    assert PMCV(mcv).predict(hist, "size", "Shoes") == "9"
    assert MRV(mcv).predict(hist, "size", "Shoes") == "10"


def test_micro_f1_with_abstention():
    m = micro_f1(["a", None, "b", "c"], ["a", "b", "b", "x"])
    assert m["precision"] == 2 / 3 and m["recall"] == 0.5
