#!/usr/bin/env bash
# Package a bundle as an MLflow model, serve it with the image and check /ping and /invocations.
#   scripts/docker_smoke.sh <image> <bundle dir>     (used by the docker and release workflows)
set -euo pipefail
image=$1
model=$(mktemp -d)/model
da-export-model "$2" "$model"
chmod -R a+rX "$model"
docker run -d --name da-smoke -p 8000:8000 -v "$model:/model:ro" "$image"
trap 'docker logs da-smoke || true; docker rm -f da-smoke >/dev/null 2>&1 || true' EXIT
for _ in $(seq 1 60); do curl -sf localhost:8000/ping >/dev/null && break; sleep 2; done
curl -sf localhost:8000/version
echo
curl -sf -X POST localhost:8000/invocations -H 'content-type: application/json' \
  -d '{"inputs":[{"history":[{"ts":1600000000,"text":"shoe","category":"shoes","aspects":{"size":"9"}}],"category":"shoes"}]}'
echo
