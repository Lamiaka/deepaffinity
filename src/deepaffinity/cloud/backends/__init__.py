"""Provider backends: add aws.py / azure.py implementing base.Backend and list them here."""

from __future__ import annotations

from .base import Backend, JobRequest


def get_backend(provider: str, env, runner=None) -> Backend:
    if provider == "gcp":
        from .gcp import GCPBackend

        return GCPBackend(env, runner)
    raise SystemExit(f"unknown provider {provider!r} (available: gcp)")


__all__ = ["Backend", "JobRequest", "get_backend"]
