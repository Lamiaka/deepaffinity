"""Token-budget micro-batches: every row once, padded size within budget, deterministic,
far less padding than fixed-size random batches; the fixed mode keeps the original order."""

import numpy as np
import torch

from deepaffinity.training.batching import (
    fixed_batches,
    padding_efficiency,
    token_budget_batches,
)


def _lengths(n=5000, seed=0):
    rng = np.random.default_rng(seed)  # skewed like real histories: many short, a long tail
    return np.minimum(rng.lognormal(6.2, 0.6, n).astype(int) + 20, 2500)


def test_every_row_once_and_within_budget():
    lengths = _lengths()
    batches = token_budget_batches(lengths, 4096, seed=1)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(lengths)))
    for b in batches:
        assert len(b) * lengths[b].max() <= 4096 or len(b) == 1


def test_long_rows_alone_when_budget_is_small():
    lengths = np.array([100, 3000, 120, 90])
    batches = token_budget_batches(lengths, 1024, seed=0)
    assert [1] in batches  # 3000 > budget: trained on its own
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]


def test_deterministic_per_seed_and_shuffled_across_epochs():
    lengths = _lengths()
    a = token_budget_batches(lengths, 4096, seed=7)
    assert a == token_budget_batches(lengths, 4096, seed=7)
    assert a != token_budget_batches(lengths, 4096, seed=8)


def test_less_padding_than_fixed_batches():
    lengths = _lengths()
    tok = padding_efficiency(lengths, token_budget_batches(lengths, 4096, seed=0))
    fixed = padding_efficiency(lengths, fixed_batches(len(lengths), 4, seed=0))
    assert tok > 0.9 and tok > fixed + 0.2


def test_fixed_batches_match_the_original_order():
    order = torch.randperm(103, generator=torch.Generator().manual_seed(5)).tolist()
    assert fixed_batches(103, 4, seed=5) == [order[i : i + 4] for i in range(0, 103, 4)]
