# UI

Lamia's UI for exploring model predictions. It only needs the inference API, which applies
the same cleaning and encoding as training (`deepaffinity.features`), using the text format
and tokenizer saved in the model bundle.

```python
from deepaffinity.inference import Predictor

p = Predictor.from_bundle("checkpoints/fashion-smollm2-135m/final")  # or a Hub repo id
history = [  # plain dicts, e.g. straight from a JSON request; raw values are fine
    {
        "ts": 1700000000,
        "event_type": "purchase",
        "text": "Nike Air Zoom running shoe",
        "category": "Clothing, Shoes & Jewelry > Men > Shoes",
        "aspects": {"Brand": "Nike", "Size": "10"},
    },
]
p.predict_proba(history, category="Clothing, Shoes & Jewelry > Men > Shoes", top_k=5)
# {"brand": [("nike", 0.41), ...], "size": [("10", 0.52), ...], "color": [...]}

emb = p.affinity_embedding(history)  # user vector, e.g. to plot users
p.score_embedding(emb, "... > Shoes")  # heads only, cheap: what production runs online
```

Batch embeddings for all users: `da-embed <config> checkpoint=<bundle>` reads
`common/events.parquet` and writes `outputs/embed/<run>/embeddings.parquet`.

## Dashboard

```bash
uv sync --extra dev --extra hub --extra dashboard   # list every extra you use: uv sync removes the others
uv run streamlit run app/dashboard.py
```

Pages: **Training** (loss / lr curves and parameter diffs from MLflow), **Evaluation**
(F1 per policy x model from `outputs/**/results.json` or MLflow eval runs), **Error analysis** (from `da-analyze`: F1 by history length, repeat vs new value and category support; then the failed predictions themselves: model vs baseline outcomes, most frequent gold → predicted mistakes, over-predicted values, categories where the model trails the baseline, and example targets with the user's purchase history), **Models** (registry
versions with their champion / challenger aliases and gate / Hub tags), **Data** (stage
manifests, eval-set sizes, label vocabularies) and **Users** (sample train or eval users, show
their history with the cutoff and targets; pick a checkpoint in the sidebar to see top-k
predictions next to the gold values). **Playground** runs a checkpoint on one sample (an eval user, a train user,
or a history you type or edit in place) and shows the final answers, the abstaining answer, top-k
probabilities per aspect, the affinity embedding after every event (with download), how the
prediction changes event by event, and the exact text the model reads. MLflow is read through its Python API (`MlflowClient`), so the dashboard works with
the local `mlflow.db` or any tracking server (`MLFLOW_TRACKING_URI`).
