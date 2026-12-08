from __future__ import annotations

import os

import torch


def pick_device(requested: str = "auto") -> torch.device:
    """auto -> cuda, then Apple MPS, then cpu."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")
    return torch.device("cpu")
