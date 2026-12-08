"""Publish a trained checkpoint to the Hugging Face Hub (checkpoints themselves stay local).

Usage: python -m deepaffinity.hub checkpoints/fashion-smollm2-135m/final <user>/deepaffinity-fashion
Requires `huggingface-cli login` or HF_TOKEN.
"""

from __future__ import annotations

import sys
from pathlib import Path


def push(checkpoint: str, repo_id: str, private: bool = True) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    card = Path(checkpoint) / "README.md"
    if not card.exists():
        card.write_text(MODEL_CARD.format(repo_id=repo_id))
    api.upload_folder(folder_path=checkpoint, repo_id=repo_id)
    return f"https://huggingface.co/{repo_id}"


MODEL_CARD = """---
library_name: transformers
tags: [recommendation, ecommerce, deepaffinity, smollm2]
---
# {repo_id}

Open replication of DeepAffinity (arXiv 2609.02468): predicts the brand, size and colour of a
user's next purchase in a category from their time-ordered history. SmolLM2-135M backbone,
per-event [CLS] Affinity Embeddings, category embedding and one linear head per aspect.
Trained on public Amazon review data, not the paper's eBay data.

```python
from deepaffinity.inference import Predictor
p = Predictor.from_bundle("{repo_id}")
```
"""


if __name__ == "__main__":
    print(push(sys.argv[1], sys.argv[2]))
