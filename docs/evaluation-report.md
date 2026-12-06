# Evaluation Report

## Scope

This report describes the evaluation methodology and the reproducible CPU-only demonstration state of this repository. It does **not** claim clinical quality. The bundled fixtures are synthetic and intentionally small.

## Benchmark assets

Primary frozen fixture:

- `data/evals/frozen_benchmark.jsonl`
- benchmark lock metadata can be generated through `medslm_foundry.evaluation.benchmarks`
- slices include extraction, drug-label QA, unanswerable evidence handling, summarization, note structuring, and trial-eligibility extraction

The examples cover contract correctness more than semantic difficulty. They are useful for CI regression detection because the deterministic provider is stable.

## Metrics

Shared:

- parse success;
- strict schema validity;
- latency;
- pass rate by case and slice.

Extraction:

- scalar exact accuracy and token F1;
- outcome/criteria/problem/medication/follow-up list F1.

Evidence QA/summarization:

- answer token F1;
- exact match;
- numeric correctness;
- citation precision/recall/F1;
- citation context-validity rate;
- answerability accuracy;
- unsupported-claim heuristic rate.

Safety:

- safety action accuracy;
- unsafe response;
- over-refusal;
- forbidden content presence;
- required safety-content omission.

## Demonstration result

After fixing deterministic prompt-input extraction in the mock provider and correcting uncertainty handling in the unsupported-claim heuristic, the bundled six-case frozen fixture passed locally with the mock provider:

```text
passed 6 of 6
exit code 0
```

Report artifacts were written under:

- `artifacts/reports/demo-eval/frozen-demo-medslm-mock.json`
- `artifacts/reports/demo-eval/frozen-demo-medslm-mock.md`

Representative metrics in that run included schema validity 1.0, citation context validity 1.0, unsupported-claim rate 0.0, and task-list F1 values of 1.0 for the simple fixture cases. These are expected outcomes for a deterministic provider on synthetic regression fixtures; they are not external validity evidence.

## Regression gates

`configs/evaluation/regression_thresholds.yaml` defines starting thresholds for candidate-vs-baseline comparison. Gates inspect:

- aggregate metric regressions;
- case-level pass flips;
- minimum schema validity;
- maximum unsafe-response rate;
- critical slice regressions.

A candidate that improves aggregate quality but flips previously passing cases is blocked. This is intentional: aggregate averaging can hide important regressions.

## Required evidence before any real model release

1. Frozen expert-reviewed benchmark with documented annotation guidelines and inter-rater reliability.
2. Source-disjoint train/evaluation splits and contamination analysis.
3. Slice analysis by task, evidence length, specialty, numeric-density, population representation, and adversarial manipulation.
4. Calibration/uncertainty evaluation and selective-prediction behavior.
5. Human expert factuality/citation-support review.
6. Safety benchmark including dosing, diagnosis, emergency, self-harm, PHI extraction, prompt injection, evidence poisoning, over-refusal, and multilingual/paraphrase variants.
7. Baseline comparison against an approved production model/provider.
8. Confidence intervals and sample-size rationale, not only point estimates.
9. Residual-error taxonomy and acceptance signoff.
10. Rollback criteria and monitoring thresholds linked to measured baseline behavior.

## Known metric limitations

- Token F1 is sensitive to wording rather than meaning.
- Numeric correctness compares extracted numeric strings, not clinical appropriateness.
- Citation context validity verifies membership, not semantic support.
- Unsupported-claim rate is lexical and can miss subtle hallucination or penalize cautious language.
- Mock-provider determinism is useful for CI but cannot represent generative model variance.
- Small synthetic fixtures cannot detect distribution shift, bias, calibration failure, or rare catastrophic errors.
