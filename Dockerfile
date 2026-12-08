# DeepAffinity model server (CPU) = `mlflow models serve` with the project's dependencies.
# The model is NOT baked in: mount an MLflow model folder at /model, or point MODEL_URI at a
# registry model (models:/deepaffinity-fashion@champion) together with MLFLOW_TRACKING_URI.
#   docker build -t deepaffinity-serve .
#   da-export-model checkpoints/<run>/final /tmp/da-model      # bundle -> MLflow model folder
#   docker run -p 8000:8000 -v /tmp/da-model:/model deepaffinity-serve
#   curl localhost:8000/invocations -H 'content-type: application/json' \
#     -d '{"inputs": [{"history": [...], "category": "Shoes"}]}'
# To bake one specific model into an image instead:
#   mlflow models build-docker -m models:/deepaffinity-fashion@champion -n deepaffinity-champion
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PORT=8000 MODEL_URI=/model MLFLOW_DISABLE_TELEMETRY=true

WORKDIR /srv
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd -m app

ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA \
      org.opencontainers.image.title="deepaffinity-serve"

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/ping')"
CMD mlflow models serve -m "$MODEL_URI" --env-manager local --host 0.0.0.0 --port "$PORT"
