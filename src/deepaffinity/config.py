"""Config loading: YAML files may name a `base:` file to inherit from; CLI key=value overrides."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    path = Path(path)
    cfg = OmegaConf.load(path)
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = OmegaConf.merge(base, cfg)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
