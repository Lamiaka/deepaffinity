"""Micro-batch plans for one epoch: which training rows go together.

Two modes, both deterministic given (seed, epoch) so a resumed run replays the same batches:
  fixed users   `micro_batch_size` rows per micro-batch in a seeded random order (default)
  token budget  rows of similar length grouped so that rows x longest row <= `batch_tokens`
                (padded tokens per micro-batch are capped, so memory and work per step are
                roughly constant: many short histories or a few long ones)
"""

from __future__ import annotations

import numpy as np
import torch


def fixed_batches(n: int, batch_size: int, seed: int) -> list[list[int]]:
    """The original order: torch.randperm, cut into consecutive micro-batches."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return [order[i : i + batch_size] for i in range(0, n, batch_size)]


def token_budget_batches(
    lengths, budget: int, seed: int, pool_batches: int = 100
) -> list[list[int]]:
    """Rows are shuffled, then taken in pools of about `pool_batches` micro-batches; each pool
    is sorted by length and cut greedily so that len(batch) * longest <= budget (a row longer
    than the budget forms a batch of its own). The micro-batches are then shuffled, so lengths
    do not drift over the epoch. Pools keep the order random beyond each pool."""
    lengths = np.asarray(lengths)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    per_batch = max(1, budget // max(1, int(lengths.mean()))) if len(lengths) else 1
    pool = max(1, pool_batches * per_batch)
    batches: list[list[int]] = []
    for s in range(0, len(order), pool):
        chunk = order[s : s + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        cur: list[int] = []
        for i in chunk:  # ascending, so the newest row is the longest
            if cur and int(lengths[i]) * (len(cur) + 1) > budget:
                batches.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            batches.append(cur)
    perm = rng.permutation(len(batches))
    return [batches[j] for j in perm]


def padding_efficiency(lengths, batches) -> float:
    """Real tokens / padded tokens over an epoch plan (1.0 = no padding)."""
    lengths = np.asarray(lengths)
    real = sum(int(lengths[b].sum()) for b in batches)
    padded = sum(len(b) * int(lengths[b].max()) for b in batches)
    return real / padded if padded else 1.0
