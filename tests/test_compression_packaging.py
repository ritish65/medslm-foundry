import pytest

from medslm_foundry.compression.packaging import package_model_artifact, render_model_card
from medslm_foundry.compression.quantization import compare_quantization
from medslm_foundry.core.errors import ModelArtifactError
from medslm_foundry.serving.model_registry import ModelRegistry


def test_compare_quantization_tradeoffs():
    comparison = compare_quantization(
        baseline_quality={"f1": 0.9, "schema": 1.0},
        quantized_quality={"f1": 0.88, "schema": 1.0},
        baseline_latency_ms=100.0,
        quantized_latency_ms=60.0,
        baseline_size_bytes=1_000,
        quantized_size_bytes=300,
    )
    assert comparison["mean_quality_delta"] == pytest.approx(-0.01)
    assert comparison["latency_speedup"] == pytest.approx(100 / 60)
    assert comparison["size_reduction_ratio"] == pytest.approx(1000 / 300)


def test_package_model_artifact_integrity_and_registry_scan(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"demo"}\n', encoding="utf-8")
    (source / "weights.bin").write_bytes(b"synthetic-weights")
    output_root = tmp_path / "artifacts"
    output = output_root / "demo-v1"
    manifest = package_model_artifact(
        source_dir=source,
        output_dir=output,
        model_id="demo-model",
        artifact_version="v1",
        license="Apache-2.0",
        dataset_versions=["dataset-v1"],
    )
    assert (output / "model_manifest.json").exists()
    assert "weights.bin" in manifest.files
    assert ModelRegistry.validate_integrity(output, manifest) == []
    registry = ModelRegistry(output_root)
    registry.scan()
    assert registry.get("demo-model").manifest.model_id == "demo-model"
    card = render_model_card(manifest, evaluation_summary="pass_rate 1.0")
    assert "not for autonomous diagnosis" in card.lower() or "requires human review" in card.lower()


def test_packaging_detects_tampering(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "weights.bin").write_bytes(b"original")
    output = tmp_path / "artifact"
    manifest = package_model_artifact(
        source_dir=source,
        output_dir=output,
        model_id="demo",
        artifact_version="v1",
        license="Apache-2.0",
    )
    (output / "weights.bin").write_bytes(b"tampered")
    errors = ModelRegistry.validate_integrity(output, manifest)
    assert errors


def test_packaging_rejects_nonempty_output(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "weights.bin").write_bytes(b"x")
    (output / "existing").write_text("x", encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="not empty"):
        package_model_artifact(
            source_dir=source,
            output_dir=output,
            model_id="demo",
            artifact_version="v1",
            license="Apache-2.0",
        )
