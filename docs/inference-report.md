# Inference Report

## Status

The CPU-only verification environment validated API behavior with the deterministic mock provider. It did not include a GPU or a production LLM serving runtime, so no production TTFT/TPOT/throughput claim is made in this repository snapshot.

The inference measurement harness is implemented in `medslm_foundry.profiling.benchmark` and exposed through `scripts/benchmark_serving.py`.

## Metrics measured by the harness

Non-streaming mode:

- request latency p50/p95/p99;
- throughput in requests/second;
- output tokens/second when returned by the API;
- success/error distribution;
- estimated cost/request and cost/million requests;
- hardware context where available.

Streaming mode additionally measures:

- time to first token (TTFT) p50/p95;
- final end-to-end latency;
- streamed token assembly and final usage payload.

TPOT and detailed KV-cache behavior are runtime-specific. They should be measured in vLLM/TGI/TensorRT-LLM or a profiler rather than inferred from FastAPI latency alone.

## Running a benchmark

```bash
python scripts/benchmark_serving.py \
  --config configs/serving/benchmark.yaml \
  --output artifacts/reports/benchmarks
```

For production-like numbers:

1. use the real provider/model/quantization;
2. run on target CPU/GPU hardware;
3. separate client and server network noise where possible;
4. warm up the model and cache paths;
5. use representative prompt/context/output-length distributions;
6. sweep concurrency rather than reporting a single point;
7. include provider-native metrics such as queue delay, batch size, KV-cache occupancy, prefill/decode throughput, and GPU memory.

## Capacity-planning method

For each concurrency point, record:

- offered requests/second;
- achieved throughput;
- p50/p95/p99 latency;
- TTFT;
- error/timeout rate;
- input/output token mix;
- GPU utilization/memory;
- estimated cost per million requests.

Choose an operating point below the latency/error knee, then add headroom for failover and traffic bursts. Do not select production replicas solely from best-case single-request latency.

## Quantization/runtime evidence required

A compressed model release must compare baseline and compressed variants on identical frozen inputs and hardware:

- quality delta by task and safety slice;
- artifact size reduction;
- memory footprint;
- TTFT/end-to-end latency/throughput changes;
- numerical/runtime compatibility;
- schema validity and citation behavior;
- rollback artifact availability.

Quantization is rejected if latency/size improvements come with unexplained quality or safety regressions.

## Local API verification

The FastAPI application was exercised locally with the mock provider for:

- health/readiness;
- PICO extraction;
- drug-label QA;
- freeform generation and SSE streaming;
- authentication failures;
- tenant rate limiting and 429 responses;
- deterministic safety routing for high-risk dosing requests;
- audit-log creation with hashes rather than raw prompts.

Those tests validate control-plane behavior, not model inference performance.
