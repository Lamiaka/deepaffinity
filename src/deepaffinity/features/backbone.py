"""Pretrained backbone loaded from a local folder in the repo.

`model.backbone` is the LOCAL folder the model is loaded from (models/SmolLM2-135M).
`model.backbone_hub_id` is where to fetch it from if that folder is missing or incomplete;
the download happens once, then everything loads locally.
"""

from __future__ import annotations

from pathlib import Path

REQUIRED = ("config.json", "tokenizer_config.json")


def ensure_backbone(model_cfg) -> str:
    """Local path of the backbone, downloading it from the Hub if needed."""
    path = Path(model_cfg.backbone)
    if all((path / f).exists() for f in REQUIRED):
        return str(path)
    hub_id = model_cfg.get("backbone_hub_id")
    if not hub_id:
        raise FileNotFoundError(
            f"backbone folder {path} not found and no model.backbone_hub_id to download from"
        )
    from huggingface_hub import snapshot_download

    print(f"Backbone not found in {path}; downloading {hub_id} from Hugging Face...")
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hub_id,
        local_dir=str(path),
        revision=model_cfg.get("backbone_revision"),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
    )
    return str(path)
