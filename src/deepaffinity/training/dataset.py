"""Reads tokenized shards from training preprocessing. No raw data, no tokenization here."""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from ..features import IGNORE


class ShardDataset(Dataset):
    """Rows stay as compact Arrow/NumPy columns; tensors are built per item, which keeps
    memory low on a laptop (hundreds of thousands of users x ~1K tokens)."""

    def __init__(self, shards_path, n_aspects: int) -> None:
        df = pd.read_parquet(
            shards_path, columns=["input_ids", "cls_positions", "categories", "labels"]
        )
        self.cols = {c: df[c].to_numpy() for c in df.columns}
        self.A = n_aspects

    def __len__(self) -> int:
        return len(self.cols["input_ids"])

    def __getitem__(self, i: int):
        K = len(self.cols["cls_positions"][i])
        return (
            torch.tensor(self.cols["input_ids"][i], dtype=torch.long),
            torch.tensor(self.cols["cls_positions"][i], dtype=torch.long),
            torch.tensor(self.cols["categories"][i], dtype=torch.long).view(K, self.A),
            torch.tensor(self.cols["labels"][i], dtype=torch.long).view(K, self.A),
        )


def collate(batch, pad_id: int) -> dict[str, torch.Tensor]:
    B = len(batch)
    L = max(len(b[0]) for b in batch)
    K = max(len(b[1]) for b in batch)
    A = batch[0][2].shape[1]
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    cls_positions = torch.zeros((B, K), dtype=torch.long)
    categories = torch.zeros((B, K, A), dtype=torch.long)
    labels = torch.full((B, K, A), IGNORE, dtype=torch.long)
    for i, (ids, pos, cats, y) in enumerate(batch):
        input_ids[i, : len(ids)] = ids
        attention_mask[i, : len(ids)] = 1
        cls_positions[i, : len(pos)] = pos
        categories[i, : len(pos)] = cats
        labels[i, : len(pos)] = y  # padded [CLS] slots keep IGNORE labels
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "cls_positions": cls_positions,
        "categories": categories,
        "labels": labels,
    }
