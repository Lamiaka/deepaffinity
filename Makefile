.PHONY: install lint test smoke preprocess mlflow
CONFIG ?= configs/smoke.yaml

install:
	pip install -e ".[dev,track,hub]"

lint:
	ruff check . && ruff format --check .

test:
	pytest -q

# offline preprocessing: shared steps, then the three pipelines
preprocess:
	da-preprocess-common $(CONFIG)
	da-preprocess-train $(CONFIG)
	da-preprocess-eval $(CONFIG)
	da-preprocess-infer $(CONFIG)

smoke:
	$(MAKE) preprocess CONFIG=configs/smoke.yaml
	da-train configs/smoke.yaml
	da-evaluate configs/smoke.yaml checkpoint=outputs/smoke/checkpoints/final
	da-embed configs/smoke.yaml checkpoint=outputs/smoke/checkpoints/final

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
