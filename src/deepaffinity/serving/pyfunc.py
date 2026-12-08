"""The trained model as a standard MLflow model (pyfunc, "models from code").

da-train logs it with log_model() below and registers it as deepaffinity-<data.name> vN, so
everything downstream uses MLflow directly:

    model = mlflow.pyfunc.load_model("models:/deepaffinity-fashion@champion")
    model.predict([{"history": [event, ...], "category": "Shoes"}])

    mlflow models serve -m models:/deepaffinity-fashion@champion --env-manager local
    curl localhost:5000/invocations -H 'content-type: application/json' \
      -d '{"inputs": [{"history": [...], "category": "Shoes"}]}'

An event is {"ts": unix seconds, "text": "...", "category": "A > B", "aspects": {"size": "m"},
"event_type"?: "purchase"}. Input goes through the same cleaning/normalisation as training
(Predictor). output="embedding" returns the Affinity Embedding instead of predictions.

The logged model holds the full bundle (weights included) under artifacts/bundle and a copy of
this package under code/, so it loads anywhere MLflow runs.
"""

from __future__ import annotations

import importlib.metadata as md
from pathlib import Path

import mlflow
from mlflow.pyfunc import PythonModel
from pydantic import BaseModel, Field


class EventIn(BaseModel):
    ts: int
    text: str = ""
    category: str = ""
    aspects: dict[str, str] = Field(default_factory=dict)
    event_type: str = "purchase"


class Request(BaseModel):
    history: list[EventIn]
    category: str = ""
    aspects: list[str] | None = None  # None = all aspects
    top_k: int = 5
    allow_unk: bool = False  # True: "<unk>" (abstain) may be returned
    output: str = "predictions"  # or "embedding"


class DeepAffinityModel(PythonModel):
    def load_context(self, context) -> None:
        from deepaffinity.inference import Predictor

        self.predictor = Predictor.from_bundle(context.artifacts["bundle"], "cpu")

    def predict(self, model_input: list[Request], params: dict | None = None) -> list[dict]:
        return [self._one(r) for r in model_input]

    def _one(self, r: Request) -> dict:
        p = self.predictor
        history = [e.model_dump() for e in r.history]
        if r.output not in ("predictions", "embedding"):
            raise ValueError(f'output must be "predictions" or "embedding", got {r.output!r}')
        if r.output == "embedding":
            return {"embedding": p.affinity_embedding(history).float().cpu().tolist()}
        unknown = set(r.aspects or []) - set(p.labels.aspect_names)
        if unknown:
            raise ValueError(f"unknown aspects {sorted(unknown)}; known: {p.labels.aspect_names}")
        probs = p.predict_proba(history, r.category, r.aspects, r.top_k, r.allow_unk)
        return {
            "category_matched": p.labels.category_id(r.category) != 0,
            "predictions": {
                a: [{"value": v, "prob": round(s, 6)} for v, s in top] for a, top in probs.items()
            },
        }


EXAMPLE = [
    {
        "history": [{"ts": 1600000000, "text": "shoe", "category": "shoes", "aspects": {}}],
        "category": "shoes",
    }
]

# runtime deps of the logged model (pinned to what trained it); the package itself is in code/
REQUIREMENTS = ["torch", "transformers", "tokenizers", "omegaconf", "pandas", "pyarrow", "numpy"]


def requirements() -> list[str]:
    return [f"{p}=={md.version(p)}" for p in REQUIREMENTS] + [f"mlflow=={mlflow.__version__}"]


def log_model(bundle: str | Path, registered_model_name: str | None = None):
    """Inside an active run: log `bundle` as an MLflow model (and register it).
    Returns mlflow's ModelInfo (registered_model_version is set when registered)."""
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=Path(__file__),  # models from code: this file, ending in set_model()
        artifacts={"bundle": str(bundle)},
        code_paths=[str(Path(__file__).resolve().parents[1])],  # the deepaffinity package
        pip_requirements=requirements(),
        input_example=EXAMPLE,
        registered_model_name=registered_model_name,
    )


def save_model(bundle: str | Path, path: str | Path) -> None:
    """Same model written to a folder instead of a run (CI image smoke test, offline use)."""
    mlflow.pyfunc.save_model(
        path,
        python_model=Path(__file__),
        artifacts={"bundle": str(bundle)},
        code_paths=[str(Path(__file__).resolve().parents[1])],
        pip_requirements=requirements(),
        input_example=EXAMPLE,
    )


def main(argv: list[str] | None = None) -> None:
    """da-export-model <bundle> <out dir>: write a bundle as an MLflow model folder."""
    import sys

    bundle, out = (argv if argv is not None else sys.argv[1:])[:2]
    save_model(bundle, out)
    print(out)


mlflow.models.set_model(DeepAffinityModel())
