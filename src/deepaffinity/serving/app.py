"""FastAPI model server.   da-serve   (or: uvicorn deepaffinity.serving.app:app)

Which model: DA_MODEL = a bundle folder, a Hub repo id, or `repo_id@revision` (pinned commit).
Device: DA_DEVICE (default cpu). Port: PORT (default 8000).

    GET  /health    model identity + lineage summary (git sha, config hash, registry version)
    POST /predict   {"history": [event, ...], "category": "...", "aspects"?: [...], "top_k"?: 5}
    POST /embed     {"history": [...]} -> the Affinity Embedding (what production would cache)

An event is {"ts": unix seconds, "text": "...", "category": "A > B", "aspects": {"size": "m"},
"event_type"?: "purchase"}. Input goes through the same cleaning/normalisation as training.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class EventIn(BaseModel):
    ts: int
    text: str = ""
    category: str = ""
    aspects: dict[str, str] = Field(default_factory=dict)
    event_type: str = "purchase"


class PredictIn(BaseModel):
    history: list[EventIn] = Field(min_length=1)
    category: str
    aspects: list[str] | None = None
    top_k: int = Field(5, ge=1, le=100)
    allow_unk: bool = False


class EmbedIn(BaseModel):
    history: list[EventIn] = Field(min_length=1)


STATE: dict[str, Any] = {}


def load(model_ref: str, device: str = "cpu") -> None:
    from ..inference import Predictor
    from ..lineage import read_bundle_lineage
    from ..modeling.bundle import resolve_bundle_path

    path = resolve_bundle_path(model_ref)
    STATE["predictor"] = Predictor.from_bundle(str(path), device)
    lin = read_bundle_lineage(path)
    STATE["info"] = {
        "model": model_ref,
        "run_name": lin.get("run_name"),
        "git_sha": lin.get("git", {}).get("sha"),
        "config_hash": lin.get("config_hash"),
        "mlflow_run_id": lin.get("mlflow_run_id"),
        "registry": lin.get("registry"),
        "step": lin.get("step"),
        "aspects": STATE["predictor"].labels.aspect_names,
        "normalizer": STATE["predictor"].labels.normalizer,
        "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "image_git_sha": os.environ.get("DA_IMAGE_GIT_SHA"),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "predictor" not in STATE:
        ref = os.environ.get("DA_MODEL")
        if not ref:
            raise RuntimeError("set DA_MODEL to a bundle folder or Hub repo id")
        load(ref, os.environ.get("DA_DEVICE", "cpu"))
    yield


app = FastAPI(title="DeepAffinity", version="1", lifespan=lifespan)


def _predictor():
    if "predictor" not in STATE:
        raise HTTPException(503, "model not loaded")
    return STATE["predictor"]


@app.get("/health")
def health() -> dict:
    _predictor()
    return {"status": "ok", **STATE["info"]}


@app.post("/predict")
def predict(req: PredictIn) -> dict:
    p = _predictor()
    unknown = set(req.aspects or []) - set(p.labels.aspect_names)
    if unknown:
        raise HTTPException(422, f"unknown aspects {sorted(unknown)}")
    t0 = time.perf_counter()
    history = [e.model_dump() for e in req.history]
    probs = p.predict_proba(history, req.category, req.aspects, req.top_k, req.allow_unk)
    return {
        "category": req.category,
        "category_matched": p.labels.category_id(req.category) != 0,
        "predictions": {
            a: {
                "value": top[0][0] if top else None,
                "top_k": [{"value": v, "prob": round(s, 6)} for v, s in top],
            }
            for a, top in probs.items()
        },
        "model": STATE["info"]["registry"] or STATE["info"]["model"],
        "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
    }


@app.post("/embed")
def embed(req: EmbedIn) -> dict:
    p = _predictor()
    emb = p.affinity_embedding([e.model_dump() for e in req.history])
    return {"dim": int(emb.numel()), "embedding": emb.float().cpu().tolist()}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
