"""Apple-silicon GPU readings for MLflow's System metrics tab.

MLflow's own system metrics read NVIDIA GPUs only. On a Mac this logs, every
MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL seconds (default 10, like MLflow):

    system/gpu_utilization_percentage   macOS IOAccelerator "Device Utilization %" (no sudo)
    system/gpu_memory_megabytes         memory PyTorch's MPS driver has allocated

Metrics named system/* are shown in the run's System metrics tab next to CPU and memory.
Does nothing on other devices or if neither reading is available.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager

import torch
from mlflow import MlflowClient

_UTIL = re.compile(r'"Device Utilization %"\s*=\s*(\d+)')


def gpu_utilization() -> float | None:
    """GPU busy % from `ioreg` (Apple silicon), or None if unavailable."""
    if not shutil.which("ioreg"):
        return None
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = _UTIL.search(out)
    return float(m.group(1)) if m else None


def gpu_memory_mb() -> float | None:
    try:
        return torch.mps.driver_allocated_memory() / 2**20
    except Exception:  # no MPS backend
        return None


def sample() -> dict[str, float]:
    readings = {
        "system/gpu_utilization_percentage": gpu_utilization(),
        "system/gpu_memory_megabytes": gpu_memory_mb(),
    }
    return {k: v for k, v in readings.items() if v is not None}


@contextmanager
def apple_gpu_metrics(run_id: str, device: torch.device):
    """Log GPU readings to `run_id` in a background thread while the block runs."""
    if device.type != "mps" or not sample():
        yield
        return
    interval = float(os.environ.get("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", 10))
    stop = threading.Event()
    client = MlflowClient()

    def loop() -> None:
        step = 0
        while not stop.wait(interval):
            now = int(time.time() * 1000)
            for key, value in sample().items():
                try:
                    client.log_metric(run_id, key, value, timestamp=now, step=step)
                except Exception:  # a missed reading must never stop training
                    pass
            step += 1

    thread = threading.Thread(target=loop, name="apple-gpu-metrics", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=interval + 5)
