"""Where each stage reads and writes: data/processed/<name>/<version>/{common,train,eval}."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    root: Path

    @classmethod
    def from_cfg(cls, cfg) -> Layout:
        return cls(Path(cfg.data.root) / cfg.data.name / str(cfg.data.version))

    @property
    def common(self) -> Path:
        return self.root / "common"

    @property
    def events(self) -> Path:
        return self.common / "events.parquet"

    @property
    def taxonomy(self) -> Path:
        """Category taxonomy (data.category_min_items), if the data version uses one."""
        return self.common / "taxonomy.json"

    @property
    def train(self) -> Path:
        return self.root / "train"

    @property
    def shards(self) -> Path:
        return self.train / "shards.parquet"

    @property
    def labels(self) -> Path:
        return self.train / "labels.json"

    def eval_dir(self, policy_name: str) -> Path:
        return self.root / "eval" / policy_name
