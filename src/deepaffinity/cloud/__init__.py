"""Running the unchanged da-* pipeline on a cloud GPU.

The training code knows nothing about clouds: a job is `da-train <config> <overrides>` inside a
container, with paths pointed at a mounted bucket. This package only adds:

  env.py        configs/env/<provider>.yaml: project, region, bucket, image, machine, spot
  backends/     one module per provider (gcp now; aws / azure plug in behind the same interface)
  entry.py      da-cloud-entry: runs INSIDE the container (restore -> train -> evaluate -> sync)
  sync.py       copies the job's local MLflow store and checkpoints to the bucket while it runs
  mlflow_import.py  copies a finished cloud run into your local mlflow.db
  launch.py     da-cloud: build | push-data | train | sweep | status | logs | pull
"""
