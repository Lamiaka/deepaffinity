"""Apple GPU readings reach the MLflow run as system/* metrics (mocked: CI has no Mac GPU)."""

import time

import mlflow
import torch

from deepaffinity.training import gpu_metrics

IOREG = """+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X>
    {
      "PerformanceStatistics" = {"Device Utilization %"=87,"Renderer Utilization %"=80}
    }"""


def test_ioreg_utilization_is_parsed(monkeypatch):
    class Done:
        stdout = IOREG

    monkeypatch.setattr(gpu_metrics.shutil, "which", lambda _: "/usr/sbin/ioreg")
    monkeypatch.setattr(gpu_metrics.subprocess, "run", lambda *a, **k: Done())
    assert gpu_metrics.gpu_utilization() == 87.0


def test_readings_are_logged_to_the_run(monkeypatch):
    monkeypatch.setenv("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "0.1")
    monkeypatch.setattr(gpu_metrics, "gpu_utilization", lambda: 55.0)
    monkeypatch.setattr(gpu_metrics, "gpu_memory_mb", lambda: 1024.0)
    mlflow.set_experiment("gpu-metrics-test")
    with mlflow.start_run() as run:
        with gpu_metrics.apple_gpu_metrics(run.info.run_id, torch.device("mps")):
            time.sleep(0.5)
    m = mlflow.get_run(run.info.run_id).data.metrics
    assert m["system/gpu_utilization_percentage"] == 55.0
    assert m["system/gpu_memory_megabytes"] == 1024.0


def test_does_nothing_off_mps():
    with gpu_metrics.apple_gpu_metrics("no-run", torch.device("cpu")):
        pass
