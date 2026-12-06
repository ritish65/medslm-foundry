# ADR 0001: Provider-neutral serving control plane

## Status

Accepted

## Context

The platform must support local Transformers models, GPU inference servers such as vLLM, and deterministic CI tests without coupling safety, validation, audit, or tenant controls to one backend. FastAPI itself is not an inference engine and should not own batching/KV-cache behavior.

## Decision

Introduce a `ModelProvider` protocol with generation, streaming, health, capabilities, and lifecycle operations. `ModelService` owns prompt construction, input safety routing, output parsing/schema validation, citation validation, cost accounting, and telemetry independent of provider.

A deterministic mock provider is included for offline tests and development. Production configuration rejects the mock provider.

## Consequences

Positive:

- provider substitution does not bypass product controls;
- CPU-only CI can test end-to-end behavior;
- vLLM/OpenAI-compatible operations can be benchmarked independently;
- local model implementation remains optional.

Negative:

- provider-specific advanced features such as guided decoding, logits processors, and native batching are not yet exposed uniformly;
- streaming final usage must be reconstructed for providers with incomplete streaming metadata;
- abstraction can hide runtime-specific performance behavior, so benchmarking remains mandatory.
