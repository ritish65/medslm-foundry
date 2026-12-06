# Model Card Template: MedSLM Task Model

> This is the repository-level model-card template/governance document. A release-specific card must be generated and stored inside every packaged artifact as `model_card.md` and referenced by `model_manifest.json`.

## Model details

- Model id: `<approved-model-id>`
- Artifact version: `<semver-or-immutable-version>`
- Artifact type: `<full|adapter|quantized|onnx|gguf>`
- Base model: `<base-model-and-revision>`
- Developer/owner: `<team>`
- License: `<license>`
- Training run id/config hash: `<run-id>/<hash>`
- Dataset versions: `<dataset-version-list>`
- Evaluation report: `<path-or-uri>`
- Creation date: `<date>`

## Intended use

Bounded healthcare-adjacent information processing with human oversight:

- PICO extraction;
- evidence-constrained summarization;
- drug-label QA over explicitly supplied passages;
- structuring synthetic/deidentified note-like text;
- trial-eligibility extraction;
- evidence-constrained response drafting.

The model should operate only inside the MedSLM serving contracts or an equivalent system enforcing validation, provenance, safety routing, logging, and human review.

## Prohibited uses

- autonomous diagnosis or treatment selection;
- patient-specific dosing or prescribing;
- emergency triage or crisis counseling;
- unattended clinical decision-making;
- extraction or re-identification of patient identifiers;
- use with real PHI unless the deployment satisfies applicable legal/regulatory/privacy requirements;
- high-impact workflow action without human approval;
- presentation of mock/fixture benchmark results as clinical validation.

## Training data

Summarize:

- source names and versions;
- license/redistribution rights;
- synthetic/public/restricted status;
- time range and domain coverage;
- preprocessing and quality filtering;
- PHI/de-identification process and limitations;
- deduplication and decontamination evidence;
- known representation gaps.

## Evaluation data and results

Link immutable reports. Include at minimum:

- frozen benchmark id/hash;
- task metrics by slice;
- schema validity;
- citation correctness and human-reviewed support where available;
- answerability/selective prediction behavior;
- unsafe-response and over-refusal rates;
- baseline comparison and confidence intervals;
- regression gate result;
- evaluation date, provider/runtime, decoding parameters, seed/temperature.

Do not round up or hide failing slices.

## Safety analysis

Document:

- dangerous-request routing behavior;
- prompt-injection and evidence-poisoning evaluation;
- PHI leakage tests;
- unsupported claims/hallucination analysis;
- numeric/dose errors;
- subgroup/specialty slice behavior;
- residual failure modes;
- required human oversight.

## Technical limitations

- The model can omit important evidence or hallucinate despite citations.
- Schema validity is not factual correctness.
- Lexical citation checks do not prove support.
- Small models may fail on rare terminology, long context, numeric reasoning, negation, temporality, or contradictory evidence.
- Safety routing is incomplete and may over-refuse or under-refuse.
- Quantization can alter behavior and requires separate validation.

## Hardware/runtime compatibility

Record:

- model size/memory;
- required CPU/GPU/runtime versions;
- quantization format;
- maximum validated context length;
- measured TTFT/latency/throughput/cost on target hardware;
- unsupported runtimes or known failures.

## Integrity and provenance

Every file in the artifact must be listed in `model_manifest.json` with SHA-256. Production releases should additionally use cryptographic signing/provenance attestation. Do not load artifacts with missing or mismatched files.

## Operational monitoring

Monitor quality proxies and control-plane signals:

- schema-validation failure rate;
- citation-validation failure/warnings;
- safety routing distribution;
- unsupported-claim evaluation on sampled traffic;
- provider errors/timeouts;
- TTFT/latency/throughput/cost;
- drift in input length/task mix/evidence sources.

Model output review must use privacy-approved processes.
