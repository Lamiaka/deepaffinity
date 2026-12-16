"""Where each stage reads and writes: data/processed/<name>/<version>/{common,train,eval}."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    root: Path
    # frozen evaluation set (preprocess.eval_set, see eval_set.py): its eval stage lives in
    # eval/set-<name>/ so it never overwrites the version's own sampled eval set in eval/
    eval_set: str | None = None

    @classmethod
    def from_cfg(cls, cfg) -> Layout:
        pre = cfg.get("preprocess") or {}
        name = pre.get("eval_set")
        return cls(Path(cfg.data.root) / cfg.data.name / str(cfg.data.version), name or None)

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

    @property
    def eval_root(self) -> Path:
        """Evaluation users (users.parquet) and one folder per target policy."""
        base = self.root / "eval"
        return base if self.eval_set is None else base / f"set-{self.eval_set}"

    def eval_dir(self, policy_name: str) -> Path:
        return self.eval_root / policy_name
