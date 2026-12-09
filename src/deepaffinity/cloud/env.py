"""Cloud target settings: configs/env/<provider>.yaml (one file per account / project)."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ENV_DIR = Path("configs/env")
REQUIRED = {"gcp": ["project", "region", "bucket", "image"]}
PLACEHOLDER = "YOUR_"


def load_env(provider: str, path: str | Path | None = None) -> DictConfig:
    path = Path(path) if path else ENV_DIR / f"{provider}.yaml"
    if not path.exists():
        raise SystemExit(f"{path} not found: copy configs/env/{provider}.yaml and fill it in")
    env = OmegaConf.load(path)
    if env.get("provider", provider) != provider:
        raise SystemExit(f"{path} is for provider {env.provider}, not {provider}")
    missing = [
        k
        for k in REQUIRED.get(provider, [])
        if not env.get(k) or PLACEHOLDER in str(OmegaConf.select(env, k, default=""))
    ]
    if missing:
        raise SystemExit(f"{path}: fill in {', '.join(missing)} (see cloud/README.md)")
    return env
