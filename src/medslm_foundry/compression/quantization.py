"""ONNX/quantization wrappers and quality-performance comparison helpers."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from medslm_foundry.core.errors import ConfigurationError, ModelArtifactError
from medslm_foundry.core.utils import atomic_write_json, sha256_file, utcnow_iso
from medslm_foundry.schemas.common import StrictModel


class QuantizationResult(StrictModel):
    format: str
    artifact_path: str
    artifact_sha256: str
    size_bytes: int = Field(ge=0)
    created_at: str = Field(default_factory=utcnow_iso)
    quality_metrics: dict[str, float] = Field(default_factory=dict)
    performance_metrics: dict[str, float] = Field(default_factory=dict)


def export_transformers_to_onnx(model_path: str | Path, output_dir: str | Path) -> Path:
    """Export a causal LM through Optimum.

    Runtime/model compatibility is heterogeneous; this function fails explicitly and
    callers must record versions and compatibility outcomes in the inference report.
    """

    try:
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ConfigurationError("ONNX export requires pip install 'medslm-foundry[onnx]'") from exc
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = ORTModelForCausalLM.from_pretrained(str(model_path), export=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    return output


def quantize_onnx_dynamic(onnx_model_dir: str | Path, output_dir: str | Path) -> QuantizationResult:
    """Apply ONNX Runtime dynamic quantization to decoder weights where supported."""

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise ConfigurationError("ONNX quantization requires onnxruntime") from exc
    source = Path(onnx_model_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    candidates = sorted(source.glob("*.onnx"))
    if not candidates:
        raise ModelArtifactError(f"no ONNX model found in {source}")
    source_model = candidates[0]
    target_model = output / source_model.name
    quantize_dynamic(str(source_model), str(target_model), weight_type=QuantType.QInt8)
    result = QuantizationResult(
        format="onnx-int8-dynamic",
        artifact_path=str(target_model),
        artifact_sha256=sha256_file(target_model),
        size_bytes=target_model.stat().st_size,
    )
    atomic_write_json(output / "quantization_result.json", result.model_dump(mode="json"))
    return result


def compare_quantization(
    baseline_quality: dict[str, float],
    quantized_quality: dict[str, float],
    baseline_latency_ms: float,
    quantized_latency_ms: float,
    baseline_size_bytes: int,
    quantized_size_bytes: int,
) -> dict[str, float]:
    """Return transparent quality/performance trade-off metrics."""

    common = sorted(set(baseline_quality) & set(quantized_quality))
    quality_deltas = [quantized_quality[key] - baseline_quality[key] for key in common]
    return {
        "mean_quality_delta": sum(quality_deltas) / max(len(quality_deltas), 1),
        "min_quality_delta": min(quality_deltas, default=0.0),
        "latency_speedup": baseline_latency_ms / max(quantized_latency_ms, 1e-9),
        "size_reduction_ratio": baseline_size_bytes / max(quantized_size_bytes, 1),
        "quality_per_latency_point": (sum(quality_deltas) / max(len(quality_deltas), 1))
        / max(baseline_latency_ms / max(quantized_latency_ms, 1e-9), 1e-9),
    }
