# Agent/Contributor Notes

## Verification commands

Use Python 3.12 and run from the repository root. Install with `python -m pip install -e ".[dev]"` first; on Windows, if the compiled mypy wheel is blocked by application-control policy, build `mypy==1.16.1` with `--no-binary mypy` instead.

```bash
export PYTHONPATH=src
pytest -q
pytest --cov=src/medslm_foundry --cov-report=term-missing
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/medslm_foundry
python scripts/build_dataset.py --config configs/data/demo.yaml --output artifacts/datasets
python scripts/evaluate.py --benchmark data/evals/frozen_benchmark.jsonl --output artifacts/reports/demo-eval --name frozen-demo --model-id medslm-mock
```

On Windows PowerShell use `$env:PYTHONPATH='src'` instead of `export`.

## Project constraints

- Runtime core must remain CPU-installable without torch/transformers/datasets.
- Do not commit real PHI, secrets, production prompts, or large model/data artifacts.
- Demo rows in `data/` must remain synthetic or appropriately licensed public text.
- Mock provider is only a test/development double and is forbidden in production settings.
- Preserve strict pydantic contracts; unknown API fields are integration bugs.
- Audit logs must store hashes, never raw prompts/evidence/outputs or API keys.
- Dataset/model versions are immutable; corrections require new versions.
- Do not weaken authentication, citation validation, schema validation, or safety routing to make tests pass.

## Style

- Prefer dependency-light, deterministic implementations with explicit errors.
- Keep heavyweight training/quantization dependencies behind optional extras and lazy imports.
- Add regression tests for every bug fix.
- Update docs when operational behavior, security assumptions, or release requirements change.
