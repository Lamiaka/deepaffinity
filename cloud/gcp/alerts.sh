#!/usr/bin/env bash
# E-mail when a da-cloud job finishes, fails, or cannot start (one-time setup).
# Usage: bash cloud/gcp/alerts.sh            (asks for the address; nothing in shell history)
#        bash cloud/gcp/alerts.sh you@example.com [PROJECT]
# The address only goes to Google (your project's notification channel); nothing is written to
# the repo.
# Creates a Cloud Monitoring e-mail channel and a log-based alert policy that fires on
#   - "[entry] JOB DONE ..." / "[entry] JOB FAILED ..." lines printed by da-cloud-entry, and
#   - Vertex AI service errors (e.g. "Resources are insufficient in region", image not found).
# Free (Cloud Monitoring alerting on logs). Safe to re-run: it reuses an existing channel/policy.
set -euo pipefail
EMAIL=${1:-}
if [ -z "$EMAIL" ]; then read -r -p "E-mail address for job alerts: " EMAIL; fi
[ -n "$EMAIL" ] || { echo "no address given"; exit 1; }
PROJECT=${2:-deepaffinity}
NAME="da-cloud job finished"

gcloud services enable monitoring.googleapis.com logging.googleapis.com --project=$PROJECT

# install the beta/alpha CLI components up front: their installer prints to stdout, which would
# otherwise end up in the captured values below
gcloud components install beta alpha --quiet
# keep only resource names ("projects/..."): gcloud may print warnings on stdout too
names() { grep '^projects/' || true; }

CHANNEL=$(gcloud beta monitoring channels list --project=$PROJECT \
  --filter="type=email AND labels.email_address=$EMAIL" --format="value(name)" | names | head -1)
if [ -z "$CHANNEL" ]; then
  CHANNEL=$(gcloud beta monitoring channels create --project=$PROJECT --type=email \
    --display-name="da-cloud ($EMAIL)" --channel-labels=email_address=$EMAIL \
    --format="value(name)" | names | head -1)
fi
[ -n "$CHANNEL" ] || { echo "could not create the e-mail channel"; exit 1; }
echo "channel: $CHANNEL"

if gcloud alpha monitoring policies list --project=$PROJECT --filter="displayName=\"$NAME\"" \
     --format="value(name)" | names | grep -q .; then
  echo "policy \"$NAME\" already exists"; exit 0
fi

POLICY=$(mktemp)
cat > "$POLICY" <<JSON
{
  "displayName": "$NAME",
  "combiner": "OR",
  "conditions": [{
    "displayName": "da-cloud job done, failed or not started",
    "conditionMatchedLog": {
      "filter": "resource.type=\\"ml_job\\" AND (textPayload:\\"[entry] JOB \\" OR (resource.labels.task_name=\\"service\\" AND severity>=ERROR))",
      "labelExtractors": {"job_id": "EXTRACT(resource.labels.job_id)", "message": "EXTRACT(textPayload)"}
    }
  }],
  "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "1800s"},
  "notificationChannels": ["$CHANNEL"],
  "documentation": {
    "mimeType": "text/markdown",
    "content": "A da-cloud training job finished or failed. Check with \`da-cloud status\` and \`da-cloud pull <run>\`."
  }
}
JSON
gcloud alpha monitoring policies create --project=$PROJECT --policy-from-file="$POLICY"
rm -f "$POLICY"
echo "done: you get an e-mail at $EMAIL when a job finishes or fails"
