# DeepAffinity model server (CPU). The model is NOT baked in: pass DA_MODEL at run time, either a
# Hub repo id (optionally @revision) or a bundle folder mounted into the container.
#   docker build -t deepaffinity-serve .
#   docker run -p 8000:8000 -e DA_MODEL=<hf-user>/deepaffinity-fashion -e HF_TOKEN deepaffinity-serve
#   docker run -p 8000:8000 -v $PWD/checkpoints/<run>/final:/model -e DA_MODEL=/model deepaffinity-serve
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf PORT=8000 DA_DEVICE=cpu

WORKDIR /srv
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve,hub]" && useradd -m app && mkdir -p /cache/hf && chown app /cache/hf

ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA \
      org.opencontainers.image.title="deepaffinity-serve"
ENV DA_IMAGE_GIT_SHA=$GIT_SHA

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["da-serve"]
