# Cloud training (GCP now; AWS / Azure can plug in later)

The experiments run in the cloud exactly as on the Mac: same configs, same `da-train` and
`da-evaluate`, same lineage, results end up in your local `mlflow.db`. Only *where* it runs
changes. One command per step:

```
da-cloud build                                         # image for the current commit
da-cloud push-data configs/fashion_5core_rndcutoff.yaml   # data version + backbone -> bucket
da-cloud train configs/fashion_5core_rndcutoff_1ep.yaml   # one job (Spot GPU)
da-cloud sweep configs/a.yaml configs/b.yaml configs/c.yaml   # several jobs in parallel
da-cloud status                                        # all jobs you submitted
da-cloud logs fashion-smollm2-135m_v3_rndcutoff_1ep    # stream one job's output
da-cloud pull fashion-smollm2-135m_v3_rndcutoff_1ep    # checkpoints, eval, MLflow runs -> local
da-gate configs/fashion_5core_rndcutoff_1ep.yaml       # as usual, locally
```

Overrides work as everywhere: `da-cloud train <config> -- train.batch_tokens=8192`.
`--no-spot` asks for an on-demand VM, `--no-evaluate` skips the in-job evaluation.

## How it fits together

| Where | What |
|---|---|
| `src/deepaffinity/cloud/launch.py` | `da-cloud` on your Mac: builds, uploads, submits, pulls |
| `src/deepaffinity/cloud/backends/gcp.py` | the only GCP-specific code (calls the `gcloud` CLI) |
| `src/deepaffinity/cloud/entry.py` | `da-cloud-entry`, what a job runs inside the container |
| `cloud/Dockerfile.train` | CUDA training image from `uv.lock` (same versions as your Mac) |
| `cloud/gcp/cloudbuild.yaml` | builds that image in Google Cloud Build (no Docker on the Mac) |
| `configs/env/gcp.yaml` | your project, region, bucket, image, GPU type, Spot on/off |

Bucket layout (`gs://<bucket>/`):

```
data/processed/<name>/<version>/   preprocessed data, uploaded by push-data
models/SmolLM2-135M/               backbone
runs/<run_name>/state/             live copy of a job: mlflow.db, mlruns/, checkpoints/, eval/
runs/<run_name>/status.json        running / done / failed (+ error)
```

Inside a job the bucket is mounted at `/gcs/<bucket>`. The job reads data and backbone from it,
trains and tracks MLflow on the VM's local disk, and copies that disk to `runs/<run>/state` every
`sync_minutes` (default 10) and at the end. A Spot VM that is preempted is restarted by Vertex
AI (up to six times); the new VM restores `state/` and continues from the last `resume.pt`
(every 500 steps), in the same MLflow run. Nothing is lost beyond the last resume point.

**"Resources are insufficient in region"** (no free L4 right now): resubmit with `--flex`. The
job then queues through Vertex AI's Dynamic Workload Scheduler until a GPU is free (up to
`max_wait_hours`, default 24; waiting costs nothing) and then runs like an on-demand VM, without
preemption. It counts against the *preemptible* L4 quota. Alternatively, use another region
(its own L4 quota, and ideally a bucket in that region).

MLflow: each job has its own sqlite store; `da-cloud pull` imports its runs (params, metrics
incl. GPU system metrics, datasets, artefacts) into your local `mlflow.db`, tagged
`cloud.source_run_id` and `cloud.job_id`, then registers the model locally. No tracking server
to run or pay for. To watch metrics live instead, run an MLflow server and set
`mlflow_tracking_uri` in `configs/env/gcp.yaml`.

Lineage: the image is tagged with the commit it was built from (`da-cloud build` and `train`
refuse uncommitted changes), and the job's lineage records that commit.

## One-time setup (about 30 minutes)

You need the Google Cloud CLI on the Mac: `brew install --cask google-cloud-sdk`, then
`gcloud auth login`. Pick a region with L4 GPUs for Vertex AI training, e.g. `europe-west4`
(Netherlands); keep bucket, image and jobs in that one region.

Steps 1-4 are scripted (safe to re-run; defaults match `configs/env/gcp.yaml`):

```
gcloud config set project deepaffinity
bash cloud/gcp/setup.sh [PROJECT] [REGION] [BUCKET]
```

It enables the APIs (Vertex AI = `aiplatform.googleapis.com`, Artifact Registry, Cloud Build,
Cloud Storage), creates the single-region bucket (Vertex AI cannot mount multi-region buckets)
and the `deepaffinity` Docker repository, creates the `deepaffinity-train` service account the
jobs run as (bucket read/write, log writing, you may launch jobs as it), and lets Cloud Build
(which runs as the Compute Engine default account) push images and write logs. No API keys or
key files are needed: your Mac uses your `gcloud` login, jobs get the service account's
credentials from Google.

5. **GPU quota** (Console → IAM & Admin → Quotas, filter "Vertex AI API"): request at least
   1 for *Custom model training Nvidia L4 GPUs per region* and the *Preemptible* (Spot)
   variant in your region; 3 if you want to run 007, 008 and 009 at once. New projects often
   start at 0, and approval can take from minutes to a day or two.
6. **Job e-mails** (optional): `bash cloud/gcp/alerts.sh` (asks for your address) sends an e-mail when a
   job finishes, fails or cannot start (log-based alert, free).
7. **Budget alert** (Billing → Budgets & alerts), e.g. €50/month with emails at 50/90/100%.
8. Fill in `configs/env/gcp.yaml` (project, bucket, image path, service account), then:

```
uv lock && uv sync --all-extras     # all extras incl. the new `cloud` one (naming only one removes the rest)
git commit -am "cloud config"         # images are built from commits
da-cloud build                        # ~10-15 min the first time
da-cloud push-data configs/fashion_5core_rndcutoff.yaml

# end-to-end check on tiny synthetic data (~10 min, mostly VM start-up):
for s in common train eval; do da-preprocess-$s configs/smoke.yaml; done
da-cloud push-data configs/smoke.yaml
da-cloud train configs/smoke.yaml --no-spot -- train.device=cuda
da-cloud status        # QUEUED/PENDING -> RUNNING -> SUCCEEDED
da-cloud pull smoke
```

If `da-cloud build` fails with a permission error, Cloud Build's service account needs
`roles/artifactregistry.writer` on the repository (newer projects build as the Compute Engine
default service account).

## Costs (check current prices on the Vertex AI pricing page)

One L4 on `g2-standard-8` costs on the order of $1 per hour on demand and much less as Spot;
plus storage (a few GB, cents per month) and Cloud Build minutes. A full epoch that takes
~19.5 h on the M4 Pro should take a fraction of that on an L4, but measure it: run the
30-step benchmark from lab book 007 as a cloud job first.

## Adding AWS or Azure later

Write `src/deepaffinity/cloud/backends/aws.py` (or `azure.py`) implementing `base.Backend`
(build_image, push_data, submit, status, logs, pull_run), list it in `backends/__init__.py`,
add `configs/env/aws.yaml`. The image, `da-cloud-entry` and the import/registration flow are
shared: the job only needs the bucket mounted at some path, passed as `--bucket-dir`
(SageMaker and Azure ML both offer mounted storage).
