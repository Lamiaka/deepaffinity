#!/usr/bin/env bash
# One-time GCP setup for da-cloud (APIs, bucket, Docker repo, service account, IAM).
# Usage: bash cloud/gcp/setup.sh [PROJECT] [REGION] [BUCKET]
# Defaults match configs/env/gcp.yaml. Safe to re-run: existing resources are skipped.
set -uo pipefail

PROJECT=${1:-deepaffinity}
REGION=${2:-europe-west4}
BUCKET=${3:-deepaffinity-runs}
SA=deepaffinity-train@$PROJECT.iam.gserviceaccount.com
ME=$(gcloud config get account 2>/dev/null)

step() { echo; echo "== $*"; }

step "1. APIs"
gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com storage.googleapis.com --project=$PROJECT

step "2. Bucket gs://$BUCKET (single region: Vertex AI cannot mount multi-region buckets)"
gcloud storage buckets describe gs://$BUCKET --project=$PROJECT >/dev/null 2>&1 \
  || gcloud storage buckets create gs://$BUCKET --project=$PROJECT \
       --location=$REGION --uniform-bucket-level-access \
  || { echo "Bucket creation failed (name taken?). Pick another and update configs/env/gcp.yaml."; exit 1; }

step "3. Docker repository"
gcloud artifacts repositories describe deepaffinity --project=$PROJECT --location=$REGION >/dev/null 2>&1 \
  || gcloud artifacts repositories create deepaffinity --project=$PROJECT \
       --repository-format=docker --location=$REGION

step "4. Service account $SA (jobs run as it)"
gcloud iam service-accounts describe $SA --project=$PROJECT >/dev/null 2>&1 \
  || gcloud iam service-accounts create deepaffinity-train --project=$PROJECT \
       --display-name="DeepAffinity training jobs"
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
    --member=serviceAccount:$SA --role=roles/storage.objectAdmin --quiet >/dev/null
gcloud projects add-iam-policy-binding $PROJECT --condition=None \
    --member=serviceAccount:$SA --role=roles/logging.logWriter --quiet >/dev/null
# you must be allowed to launch jobs as it
gcloud iam service-accounts add-iam-policy-binding $SA --project=$PROJECT \
    --member=user:$ME --role=roles/iam.serviceAccountUser --quiet >/dev/null

step "5. Cloud Build (runs as the Compute Engine default account): push images, write logs"
NUM=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
for R in roles/artifactregistry.writer roles/logging.logWriter roles/storage.objectViewer; do
  gcloud projects add-iam-policy-binding $PROJECT --condition=None \
      --member=serviceAccount:$NUM-compute@developer.gserviceaccount.com --role=$R --quiet >/dev/null
done

echo
echo "Done. Remaining manual steps: GPU quota and budget alert (see cloud/README.md)."
