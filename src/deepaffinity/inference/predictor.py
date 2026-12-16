"""Online inference: raw events in, per-aspect probabilities out. Used by evaluation and app/.

Input goes through the same shared steps as preprocessing (features.clean_event,
features.encode_history) with the text format and tokenizer stored in the model bundle.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from ..features import (
    Event,
    LabelSpace,
    TextFormat,
    clean_event,
    encode_history,
    events_from_records,
)
from ..modeling import load_bundle


class Predictor:
    def __init__(
        self,
        model,
        tokenizer,
        labels: LabelSpace,
        fmt: TextFormat,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.labels = labels
        self.fmt = fmt
        self.device = device

    @classmethod
    def from_bundle(cls, path: str, device: str = "cpu") -> Predictor:
        model, tok, labels, fmt, _ = load_bundle(path, device)
        return cls(model, tok, labels, fmt, device)

    # input handling -----------------------------------------------------------------
    @property
    def kept_aspects(self) -> list[str]:
        """Aspects kept on incoming history events: the targets, plus the context aspects the
        model was trained to see (TextFormat.history_aspects)."""
        shown = self.fmt.history_aspects or ()
        return list(dict.fromkeys([*self.labels.aspect_names, *shown]))

    def prepare(self, history: Iterable[Event] | Iterable[Mapping[str, Any]]) -> list[Event]:
        """Accepts Events or plain dicts (e.g. JSON from a UI); cleans like preprocessing."""
        history = list(history)
        if history and not isinstance(history[0], Event):
            history = events_from_records(history)
        out = []
        for e in sorted(history, key=lambda e: e.ts):
            e = clean_event(e, self.kept_aspects, normalizer=self.labels.normalizer)
            out.append(replace(e, category=self.labels.cut_category(e.category)))
        return out

    # model calls --------------------------------------------------------------------
    def affinity_embedding(self, history) -> torch.Tensor:
        """Embedding at the last event's [CLS], shape (H,). What production caches offline."""
        return self.affinity_embeddings([history])[0]

    @torch.no_grad()
    def affinity_embeddings(self, histories: Sequence, batch_size: int = 32) -> torch.Tensor:
        """Batched affinity_embedding for many histories: (N, H), in input order.

        Histories are sorted by length so each batch pads little; padding is on the right, so
        the causal backbone gives every [CLS] the same state as an unpadded single pass."""
        encs = []
        for h in histories:
            events = self.prepare(h)
            if not events:
                raise ValueError("empty history")
            encs.append(encode_history(events, self.tok, self.fmt))
        hidden = self.model.backbone.config.hidden_size
        out = torch.empty(len(encs), hidden, device=self.device)
        order = sorted(range(len(encs)), key=lambda i: len(encs[i].input_ids))
        pad = self.tok.pad_token_id
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            L = max(len(encs[i].input_ids) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                n = len(encs[i].input_ids)
                ids[r, :n] = torch.tensor(encs[i].input_ids)
                mask[r, :n] = 1
            pos = torch.tensor([[encs[i].cls_positions[-1]] for i in idx])
            emb = self.model.affinity_embeddings(
                ids.to(self.device), mask.to(self.device), pos.to(self.device)
            )
            out[torch.tensor(idx, device=self.device)] = emb[:, 0].to(out.dtype)
        return out

    @torch.no_grad()
    def score_embedding(
        self, emb: torch.Tensor, category: str, aspects: Sequence[str] | None = None
    ) -> dict[str, torch.Tensor]:
        """Heads only: cached embedding + category -> {aspect: probabilities}. Cheap, online."""
        aspects = list(aspects or self.labels.aspect_names)
        cats = torch.full(
            (1, 1, len(self.model.aspects)),
            self.labels.category_id(self.labels.cut_category(category)),
            device=emb.device,
        )
        logits = self.model.head_logits(emb.view(1, 1, -1), cats)
        return {a: logits[a][0, 0].float().softmax(-1) for a in aspects}

    def predict_proba(
        self,
        history,
        category: str,
        aspects: Sequence[str] | None = None,
        top_k: int = 10,
        allow_unk: bool = True,
    ) -> dict[str, list[tuple[str, float]]]:
        """Top-k (value, probability) per aspect; allow_unk=False drops "<unk>" from the list."""
        probs = self.score_embedding(self.affinity_embedding(history), category, aspects)
        out = {}
        for a, p in probs.items():
            unk = self.labels.aspects[a].unk_id
            if not allow_unk and unk is not None and p.numel() > 1:
                p = p.clone()
                p[unk] = -1.0
            vals, idx = p.topk(min(top_k, p.numel() - (not allow_unk and unk is not None)))
            out[a] = [
                (self.labels.aspects[a].decode(i), v)
                for v, i in zip(vals.tolist(), idx.tolist(), strict=True)
            ]
        return out

    def predict_many(
        self, history, queries: Sequence[tuple[str, str]], allow_unk: bool = False
    ) -> list[str]:
        """Top value for each (aspect, category), sharing one backbone pass.

        allow_unk=False (default): the best KNOWN value, so the model always commits, like the
        heuristic baselines. allow_unk=True: "<unk>" may win, which metrics treat as abstaining.
        """
        return self.predict_from_embedding(self.affinity_embedding(history), queries, allow_unk)

    def predict_from_embedding(
        self, emb: torch.Tensor, queries: Sequence[tuple[str, str]], allow_unk: bool = False
    ) -> list[str]:
        """predict_many for a precomputed embedding (heads only; see affinity_embeddings)."""
        out = []
        for aspect, category in queries:
            p = self.score_embedding(emb, category, [aspect])[aspect]
            vocab = self.labels.aspects[aspect]
            if not allow_unk and vocab.unk_id is not None and p.numel() > 1:
                p = p.clone()
                p[vocab.unk_id] = -1.0
            out.append(vocab.decode(int(p.argmax())))
        return out
