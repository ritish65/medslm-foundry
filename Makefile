PYTHON ?= python
export PYTHONPATH ?= src

.PHONY: install dev-install lint format typecheck test test-cov verify dataset evaluate benchmark train-tiny docker-build docker-up docker-down serve clean

install:
	$(PYTHON) -m pip install -e .

dev-install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

typecheck:
	mypy src/medslm_foundry

test:
	pytest -q

test-cov:
	pytest -q --cov=medslm_foundry --cov-report=term-missing

verify: lint typecheck test

dataset:
	$(PYTHON) scripts/build_dataset.py --config configs/data/demo.yaml --output artifacts/datasets

evaluate:
	$(PYTHON) scripts/evaluate.py --benchmark data/evals/frozen_benchmark.jsonl --output artifacts/reports/demo-eval --name frozen-demo --model-id medslm-mock

benchmark:
	$(PYTHON) scripts/benchmark_serving.py --config configs/serving/benchmark.yaml --output artifacts/reports/benchmarks

train-tiny:
	$(PYTHON) scripts/train_tiny.py --config configs/training/tiny_cpu_smoke.yaml

docker-build:
	docker build -f infra/docker/Dockerfile -t medslm-foundry:local .

docker-up:
	docker compose -f infra/docker/docker-compose.yml up --build

docker-down:
	docker compose -f infra/docker/docker-compose.yml down

serve:
	uvicorn medslm_foundry.serving.app:app --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml dist build
