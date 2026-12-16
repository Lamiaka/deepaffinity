"""How users and time are split between training and evaluation.  (data.split.mode)

temporal       (paper) one global date: training sees events before data.split_ts from all
               users; evaluation histories end at split_ts and targets come after it.
random_cutoff  users are split: a seeded fraction is held out for evaluation and never
               trained on. Each held-out user gets their OWN random cutoff, drawn uniformly
               among the points of their history that have a purchase after them. Training
               users contribute their whole history (every [CLS] position is already a
               cutoff). Optional data.split.max_cutoff_ts caps everything at a global date,
               combining both protections.

Both modes are deterministic given data.split.seed.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from ..features import Event

FAR_FUTURE = 2**62
TEMPORAL = "temporal"
RANDOM_CUTOFF = "random_cutoff"


@dataclass(frozen=True)
class SplitSpec:
    mode: str = TEMPORAL
    split_ts: int | None = None  # temporal mode
    eval_user_frac: float = 0.1  # random_cutoff mode
    max_cutoff_ts: int | None = None  # random_cutoff mode, optional global cap
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in (TEMPORAL, RANDOM_CUTOFF):
            raise ValueError(f"data.split.mode must be {TEMPORAL!r} or {RANDOM_CUTOFF!r}")
        if self.mode == TEMPORAL and self.split_ts is None:
            raise ValueError("temporal split needs data.split_ts")

    @classmethod
    def from_cfg(cls, cfg) -> SplitSpec:
        s = cfg.data.get("split") or {}
        mode = s.get("mode", TEMPORAL)
        split_ts = cfg.data.get("split_ts")
        max_cut = s.get("max_cutoff_ts")
        return cls(
            mode=mode,
            split_ts=None if split_ts is None else int(split_ts),
            eval_user_frac=float(s.get("eval_user_frac", 0.1)),
            max_cutoff_ts=None if max_cut is None else int(max_cut),
            seed=int(s.get("seed", cfg.seed)),
        )

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    # ---- roles ---------------------------------------------------------------------
    def is_eval_user(self, user_id: str) -> bool:
        """Stable per-user coin flip (random_cutoff mode); independent of dataset order."""
        h = hashlib.sha256(f"{self.seed}:{user_id}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64 < self.eval_user_frac

    def train_users(self, user_ids) -> list[str]:
        if self.mode == TEMPORAL:
            return list(user_ids)
        return [u for u in user_ids if not self.is_eval_user(u)]

    # ---- training view ---------------------------------------------------------------
    @property
    def train_limit_ts(self) -> int:
        """Nothing at or after this time is used for training (history or labels)."""
        if self.mode == TEMPORAL:
            return int(self.split_ts)
        return self.max_cutoff_ts if self.max_cutoff_ts is not None else FAR_FUTURE

    # ---- evaluation cutoffs --------------------------------------------------------
    def candidate_cutoffs(self, events: Sequence[Event]) -> list[int]:
        """Cutoff times with history before them and a purchase at or after them."""
        if self.mode == TEMPORAL:
            s = int(self.split_ts)
            ok = any(e.ts < s for e in events) and any(e.ts >= s and e.is_purchase for e in events)
            return [s] if ok else []
        first = events[0].ts if events else None
        cands = sorted({e.ts for e in events if e.is_purchase and e.ts > first})
        if self.max_cutoff_ts is not None:
            cands = [c for c in cands if c >= self.max_cutoff_ts]
        return cands

    def user_cutoff(self, user_id: str, events: Sequence[Event]) -> int | None:
        """The user's evaluation cutoff (None if no eligible one); seeded per user."""
        cands = self.candidate_cutoffs(events)
        if not cands:
            return None
        return random.Random(f"{self.seed}:cutoff:{user_id}").choice(cands)

    def eval_set_key(self, user_id: str) -> int:
        """Per-user rank for frozen eval sets: the smallest keys are kept. Depends only on the
        user's own id, so other users joining or leaving the data never change who is in."""
        return int.from_bytes(
            hashlib.sha256(f"{self.seed}:evalset:{user_id}".encode()).digest()[:8]
        )

    def eval_cutoffs(
        self, histories: Mapping[str, Sequence[Event]], max_users: int | None
    ) -> pd.DataFrame:
        """One row per evaluation user: (user_id, cutoff_ts). Seeded and order-independent."""
        users = sorted(histories)
        if self.mode == RANDOM_CUTOFF:
            users = [u for u in users if self.is_eval_user(u)]
        rows = []
        for u in users:
            cutoff = self.user_cutoff(u, histories[u])
            if cutoff is not None:
                rows.append((u, cutoff))
        # NB: sample() picks list POSITIONS, so one user more or less anywhere in the data
        # reshuffles most of the sample. Frozen eval sets (eval_set.py) avoid this.
        if max_users and len(rows) > max_users:
            rows = sorted(random.Random(self.seed).sample(rows, max_users))
        return pd.DataFrame(rows, columns=["user_id", "cutoff_ts"])
