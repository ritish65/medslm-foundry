import json

import pytest

from medslm_foundry.schemas.training import TinyTransformerConfig, TrainingConfig
from medslm_foundry.serving.cost import build_usage, estimate_cost_usd
from medslm_foundry.serving.rate_limit import InMemoryRateLimiter
from medslm_foundry.training.model_selection import DEFAULT_CRITERIA, create_scorecard, rank_scorecards
from medslm_foundry.training.tracking import LocalExperimentTracker


def test_tiny_transformer_config_validation():
    config = TinyTransformerConfig(vocab_size=1000, hidden_size=64, num_attention_heads=4)
    assert config.feedforward_size == 256
    with pytest.raises(ValueError, match="divisible"):
        TinyTransformerConfig(vocab_size=1000, hidden_size=62, num_attention_heads=4)


def test_experiment_tracker_records_immutable_run_lifecycle(tmp_path):
    tracker = LocalExperimentTracker(tmp_path)
    config = TrainingConfig(
        experiment_name="unit", output_dir=tmp_path / "out", dataset_version="v1", max_steps=1
    )
    record = tracker.start_run(config, hardware={"platform": "unit-test"})
    tracker.log_metrics(record.run_id, {"loss": 2.5}, step=1)
    finished = tracker.finish_run(record.run_id, metrics={"eval_loss": 2.0}, artifact_uri="artifacts/demo")
    assert finished.completed_at
    assert finished.metrics["eval_loss"] == 2.0
    metrics_lines = (
        (tracker.run_dir(record.run_id) / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    )
    assert json.loads(metrics_lines[0])["loss"] == 2.5
    assert tracker.list_runs()[0].run_id == record.run_id


def test_model_selection_scorecard_weighting_and_ranking():
    scores = dict.fromkeys(DEFAULT_CRITERIA, (3.0, "unit evidence"))
    low = create_scorecard("low", scores)
    high_scores = scores | {"license_suitability": (5.0, "permissive license")}
    high = create_scorecard("high", high_scores, weights={"license_suitability": 3.0})
    assert high.weighted_score > low.weighted_score
    assert rank_scorecards([low, high])[0].model_id == "high"
    with pytest.raises(ValueError, match="missing scorecard"):
        create_scorecard("bad", {"license_suitability": (5.0, "x")})


def test_cost_accounting_is_explicit():
    assert estimate_cost_usd(
        1_000_000, 500_000, input_cost_per_million=2.0, output_cost_per_million=10.0
    ) == pytest.approx(7.0)
    usage = build_usage(100, 50, input_cost_per_million=1.0, output_cost_per_million=2.0)
    assert usage.total_tokens == 150
    assert usage.estimated_cost_usd == pytest.approx(0.0002)


def test_in_memory_rate_limiter_fixed_window():
    import asyncio

    async def scenario():
        limiter = InMemoryRateLimiter(limit=2, window_seconds=60)
        first = await limiter.acquire("tenant")
        second = await limiter.acquire("tenant")
        third = await limiter.acquire("tenant")
        other = await limiter.acquire("other-tenant")
        return first, second, third, other

    first, second, third, other = asyncio.run(scenario())
    assert first.allowed and second.allowed
    assert not third.allowed
    assert third.retry_after_seconds > 0
    assert other.allowed
