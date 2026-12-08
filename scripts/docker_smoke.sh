#!/usr/bin/env bash
# Start the serving image on a model bundle and check /health and /predict.
#   scripts/docker_smoke.sh <image> <bundle dir>     (used by the docker and release workflows)
set -euo pipefail
image=$1
bundle=$(cd "$2" && pwd)
chmod -R a+rX "$bundle"
docker run -d --name da-smoke -p 8000:8000 -v "$bundle:/model:ro" -e DA_MODEL=/model "$image"
trap 'docker logs da-smoke || true; docker rm -f da-smoke >/dev/null 2>&1 || true' EXIT
for _ in $(seq 1 30); do curl -sf localhost:8000/health >/dev/null && break; sleep 2; done
curl -sf localhost:8000/health | python -m json.tool
curl -sf -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"history":[{"ts":1600000000,"text":"shoe","category":"shoes","aspects":{"size":"9"}}],"category":"shoes"}'
echo
