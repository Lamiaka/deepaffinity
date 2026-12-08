import pytest

from deepaffinity.features import add_special_tokens
from deepaffinity.tiny_tokenizer import tiny_tokenizer


@pytest.fixture(scope="session")
def tok():
    t = tiny_tokenizer()
    add_special_tokens(t)
    return t


@pytest.fixture(autouse=True, scope="session")
def _mlflow_sandbox(tmp_path_factory):
    """Every run a test makes goes to a throwaway database, never the repo's mlflow.db."""
    import os

    db = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    old = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{db}"
    import mlflow

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])  # run files beside the db too,
    mlflow.create_experiment(
        "deepaffinity", artifact_location=str(db.parent / "mlruns")
    )  # not ./mlruns
    yield
    if old is None:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    else:
        os.environ["MLFLOW_TRACKING_URI"] = old
