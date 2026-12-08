import pytest
from helpers import purchase as p

from deepaffinity.preprocess.targets import (
    DAY,
    TargetPolicy,
    evaluation_targets,
    training_targets,
)

P24 = TargetPolicy(horizon_hours=24)


def test_training_respects_24h_horizon():
    events = [p(0, size="m"), p(3600, size="s"), p(2 * DAY, size="l")]
    t = {(x.event_index, x.value) for x in training_targets(events, ["size"], P24, 10 * DAY)}
    # the purchase one hour later is in the same session and must not be the label
    assert t == {(0, "l"), (1, "l")}


def test_training_never_uses_post_split_purchases():
    events = [p(0, size="m"), p(10 * DAY, size="l")]
    assert training_targets(events, ["size"], P24, limit_ts=5 * DAY) == []


def test_training_window_limits_lookahead():
    events = [p(0, size="m"), p(3 * DAY, size="s"), p(20 * DAY, size="l")]
    windowed = training_targets(events, ["size"], TargetPolicy(window_days=7), 100 * DAY)
    unbounded = training_targets(events, ["size"], P24, 100 * DAY)
    assert {(t.event_index, t.value) for t in windowed} == {(0, "s")}
    assert {(t.event_index, t.value) for t in unbounded} == {(0, "s"), (1, "l")}


def test_training_skips_purchases_without_the_aspect():
    events = [p(0), p(2 * DAY), p(3 * DAY, color="red")]
    t = training_targets(events, ["color"], P24, 10 * DAY)
    assert [(x.event_index, x.value) for x in t] == [(0, "red"), (1, "red")]


def test_training_rejects_all_selection():
    with pytest.raises(ValueError):
        training_targets([p(0)], ["size"], TargetPolicy(selection="all"), DAY)


def test_eval_targets_come_after_split_and_horizon():
    split = 10 * DAY
    events = [
        p(0, size="s"),
        p(split - 3600, size="m"),
        p(split + 3600, size="x"),
        p(split + 2 * DAY, size="l"),
        p(split + 3 * DAY, size="xl"),
    ]
    first = evaluation_targets(
        events, ["size"], TargetPolicy(horizon_hours=24, window_days=7), split
    )
    # history ends 1h before split; the purchase 2h after it is inside the horizon
    assert [(t.event_index, t.value) for t in first] == [(1, "l")]
    allp = evaluation_targets(
        events, ["size"], TargetPolicy(horizon_hours=24, window_days=7, selection="all"), split
    )
    assert [t.value for t in allp] == ["l", "xl"]
    assert (
        evaluation_targets(events, ["size"], TargetPolicy(horizon_hours=0, window_days=7), split)[
            0
        ].value
        == "x"
    )


def test_eval_window_end_is_exclusive():
    split = 10 * DAY
    events = [p(0, size="s"), p(split + 8 * DAY, size="l")]
    pol = TargetPolicy(horizon_hours=24, window_days=7)  # ends at split + 8 days
    assert evaluation_targets(events, ["size"], pol, split) == []
