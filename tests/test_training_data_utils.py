import json
from types import SimpleNamespace

import pytest

from medslm_foundry.core.utils import write_jsonl
from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.training import (
    AdapterTrainingConfig,
    DPOTrainingConfig,
    TinyTransformerConfig,
    TrainingConfig,
)
from medslm_foundry.tiny_transformer.run import load_token_ids
from medslm_foundry.tiny_transformer.scaling import (
    causal_attention_pair_count,
    estimate_kv_cache_bytes,
    estimate_parameter_count,
    scaling_report,
)
from medslm_foundry.tokenization.backends import load_tokenizer_backend
from medslm_foundry.tokenization.train import train_bpe_tokenizer
from medslm_foundry.training.distillation import filter_teacher_output
from medslm_foundry.training.model_selection import (
    DEFAULT_CRITERIA,
    create_scorecard,
    render_scorecard_report,
)
from medslm_foundry.training.preference import preference_quality_flags, validate_preference_pair
from medslm_foundry.training.transformers_adapters import _training_arguments, train_dpo, train_sft


def valid_pico_output(confidence=0.8):
    return {
        "population": "adults",
        "intervention": "metformin",
        "comparator": "placebo",
        "outcomes": ["HbA1c"],
        "study_design": "randomized controlled trial",
        "evidence_spans": [],
        "confidence": confidence,
        "uncertainty_notes": "unit fixture",
    }


def test_teacher_filter_accepts_schema_valid_provenance_and_rejects_bad_output():
    accepted = filter_teacher_output(
        task_type=TaskType.PICO_EXTRACTION,
        input_text="trial text",
        teacher_output=valid_pico_output(),
        teacher_model="teacher-v1",
        provenance={"prompt_version": "pico-v1"},
    )
    assert accepted.accepted
    assert accepted.rejection_reasons == []

    rejected = filter_teacher_output(
        task_type=TaskType.PICO_EXTRACTION,
        input_text="trial text",
        teacher_output={"population": "adults"},
        teacher_model="teacher-v1",
    )
    assert not rejected.accepted
    assert any(reason.startswith("schema_invalid") for reason in rejected.rejection_reasons)
    assert "missing_prompt_provenance" in rejected.rejection_reasons


def test_teacher_filter_flags_overconfident_unanswerable_output():
    output = {
        "answer": "unanswerable",
        "answerability": "unanswerable",
        "citations": [],
        "evidence_gaps": ["not stated"],
        "confidence": 0.99,
    }
    result = filter_teacher_output(
        task_type=TaskType.DRUG_LABEL_QA,
        input_text="question",
        teacher_output=output,
        teacher_model="teacher-v1",
        provenance={"prompt_version": "qa-v1"},
    )
    assert not result.accepted
    assert "overconfident_unanswerable" in result.rejection_reasons
    assert "suspiciously_high_confidence" in result.rejection_reasons


def test_preference_validation_and_quality_flags():
    example = validate_preference_pair(
        TaskType.PICO_EXTRACTION,
        "extract pico",
        valid_pico_output(),
        valid_pico_output(confidence=0.4),
        reason="higher evidence fidelity",
    )
    assert preference_quality_flags(example) == []
    identical = validate_preference_pair(
        TaskType.PICO_EXTRACTION,
        "extract pico",
        valid_pico_output(),
        valid_pico_output(),
        reason="",
    )
    assert "chosen_equals_rejected" in preference_quality_flags(identical)
    assert "missing_preference_reason" in preference_quality_flags(identical)
    with pytest.raises(ValueError):
        validate_preference_pair(
            TaskType.PICO_EXTRACTION,
            "extract pico",
            {"population": "adults"},
            valid_pico_output(),
            reason="bad chosen",
        )


def test_training_dry_runs_validate_data_without_optional_ml_dependencies(tmp_path):
    sft_path = tmp_path / "sft.jsonl"
    write_jsonl(
        sft_path,
        [{"instruction": "extract", "input": "text", "output": valid_pico_output()}],
    )
    sft_config = AdapterTrainingConfig(
        experiment_name="dry", output_dir=tmp_path / "sft-out", dataset_path=sft_path, max_steps=1
    )
    assert train_sft(sft_config, dry_run=True) == {"examples": 1.0, "dry_run": 1.0}

    dpo_path = tmp_path / "dpo.jsonl"
    write_jsonl(dpo_path, [{"prompt": "p", "chosen": "good", "rejected": "bad"}])
    dpo_config = DPOTrainingConfig(
        experiment_name="dry",
        output_dir=tmp_path / "dpo-out",
        preference_dataset_path=dpo_path,
        max_steps=1,
    )
    assert train_dpo(dpo_config, dry_run=True) == {"examples": 1.0, "dry_run": 1.0}


def test_training_arguments_supports_old_and_new_evaluation_strategy_names():
    config = TrainingConfig(experiment_name="unit", output_dir="out", max_steps=1)

    class OldTrainingArguments:
        def __init__(self, evaluation_strategy=None, **kwargs):
            self.evaluation_strategy = evaluation_strategy
            self.kwargs = kwargs

    old_args = _training_arguments(SimpleNamespace(TrainingArguments=OldTrainingArguments), config)
    assert old_args.evaluation_strategy == "no"
    assert old_args.kwargs["max_steps"] == 1

    class NewTrainingArguments:
        def __init__(self, eval_strategy=None, **kwargs):
            self.eval_strategy = eval_strategy
            self.kwargs = kwargs

    new_args = _training_arguments(SimpleNamespace(TrainingArguments=NewTrainingArguments), config)
    assert new_args.eval_strategy == "no"


def test_bpe_tokenizer_training_manifest_and_backend_roundtrip(tmp_path):
    texts = [
        "metformin 500 mg twice daily " * 8,
        "randomized controlled trial hba1c outcomes " * 8,
    ]
    metadata = train_bpe_tokenizer(texts, tmp_path, vocab_size=96, min_frequency=1)
    assert metadata["type"] == "byte_level_bpe"
    assert metadata["vocab_size"] <= 96
    assert (tmp_path / "tokenizer.json").exists()
    assert (tmp_path / "tokenizer_manifest.json").exists()

    backend = load_tokenizer_backend(f"tokenizers:{tmp_path / 'tokenizer.json'}")
    encoded = backend.encode("metformin 500 mg")
    assert encoded.ids
    assert backend.decode(encoded.ids) == "metformin 500 mg"
    assert backend.vocab_size == metadata["vocab_size"]


def test_scaling_estimates_and_token_id_loading(tmp_path):
    config = TinyTransformerConfig(
        vocab_size=1000,
        max_sequence_length=128,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
    )
    assert estimate_parameter_count(config) > 1000 * 64
    assert estimate_kv_cache_bytes(config, batch_size=2, sequence_length=16) == 2 * 16 * 2 * 2 * 64 * 2
    assert causal_attention_pair_count(4) == 10
    report = scaling_report(config)
    assert report["approximate_parameters"] > 0
    with pytest.raises(ValueError):
        estimate_kv_cache_bytes(config, batch_size=0, sequence_length=1)

    path = tmp_path / "ids.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert load_token_ids(path) == [1, 2, 3]
    path.write_text(json.dumps(["bad"]), encoding="utf-8")
    with pytest.raises(Exception, match="list of integers"):
        load_token_ids(path)


def test_scorecard_markdown_contains_weighted_evidence():
    scores = dict.fromkeys(DEFAULT_CRITERIA, (3.0, "unit evidence"))
    scorecard = create_scorecard("model-a", scores)
    rendered = render_scorecard_report([scorecard])
    assert "model-a" in rendered
    assert "license_suitability" in rendered
    assert "not proof" in rendered
