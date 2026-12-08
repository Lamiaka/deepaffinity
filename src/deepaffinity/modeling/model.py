"""DeepAffinity: causal SLM backbone + category embedding + one linear head per aspect."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import IGNORE


class DeepAffinity(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        n_categories: int,
        aspect_sizes: dict[str, int],
        category_dim: int = 64,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        hidden = backbone.config.hidden_size
        self.aspects = list(aspect_sizes)
        # index 0 = unknown category (see LabelSpace.category_id)
        self.category_emb = nn.Embedding(n_categories + 1, category_dim)
        self.heads = nn.ModuleDict(
            {a: nn.Linear(hidden + category_dim, n) for a, n in aspect_sizes.items()}
        )

    def affinity_embeddings(self, input_ids, attention_mask, cls_positions) -> torch.Tensor:
        """Last-layer hidden states at [CLS] positions: (B, K, H)."""
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        idx = cls_positions.unsqueeze(-1).expand(-1, -1, h.size(-1))
        return torch.gather(h, 1, idx)

    def head_logits(self, emb: torch.Tensor, categories: torch.Tensor) -> dict[str, torch.Tensor]:
        """emb (B, K, H), categories (B, K, A) -> {aspect: (B, K, V_a)}."""
        out = {}
        for a_i, a in enumerate(self.aspects):
            x = torch.cat([emb, self.category_emb(categories[..., a_i])], dim=-1)
            out[a] = self.heads[a](x)
        return out

    def forward(self, input_ids, attention_mask, cls_positions, categories, labels=None):
        emb = self.affinity_embeddings(input_ids, attention_mask, cls_positions)
        logits = self.head_logits(emb, categories)
        loss = None
        if labels is not None:
            losses = []
            for a_i, a in enumerate(self.aspects):
                y = labels[..., a_i]
                if (y != IGNORE).any():
                    lg = logits[a]
                    losses.append(
                        F.cross_entropy(
                            lg.reshape(-1, lg.size(-1)).float(),
                            y.reshape(-1),
                            ignore_index=IGNORE,
                            reduction="sum",
                        )
                    )
            n = (labels != IGNORE).sum().clamp(min=1)
            # a batch with no labels still yields a (zero) loss connected to the graph
            loss = torch.stack(losses).sum() / n if losses else emb.sum() * 0.0
        return {"loss": loss, "logits": logits}


def build_model(model_cfg, tokenizer, labels) -> DeepAffinity:
    from transformers import AutoConfig, AutoModel

    if model_cfg.get("random_init"):
        backbone = AutoModel.from_config(AutoConfig.for_model(**model_cfg.random_init))
    else:
        from ..features.backbone import ensure_backbone

        backbone = AutoModel.from_pretrained(ensure_backbone(model_cfg), dtype=torch.float32)
    backbone.resize_token_embeddings(len(tokenizer))
    if model_cfg.get("gradient_checkpointing"):
        enable = getattr(backbone, "activation_checkpointing_enable", None)
        (enable or backbone.gradient_checkpointing_enable)()
    return DeepAffinity(
        backbone,
        n_categories=len(labels.categories),
        aspect_sizes={a: len(v) for a, v in labels.aspects.items()},
        category_dim=model_cfg.get("category_dim", 64),
    )
