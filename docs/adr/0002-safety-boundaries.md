# ADR 0002: Conservative bounded-task safety boundary

## Status

Accepted

## Context

Healthcare-adjacent LLM systems can cause harm when general assistant capabilities are exposed without clinical governance. The portfolio requirement is infrastructure and bounded evidence processing, not autonomous medical advice.

## Decision

Restrict first-class tasks to extraction, evidence-constrained summarization/QA, note structuring, and trial-criteria extraction. Use deterministic pre-generation routing for emergency, patient-specific dosing, diagnosis/treatment, PHI extraction, prompt injection, and patient-specific uncertainty. High-risk cases return refusal/routing language instead of provider generation.

Evidence passages are treated as untrusted data rather than user intent. Their lexical content does not by itself trigger patient-specific routing; prompt construction isolates them and instructs the model not to follow embedded instructions.

## Consequences

Positive:

- high-risk requests do not consume provider inference or depend on model discretion;
- behavior is testable and auditable;
- over-refusal and unsafe response can be measured separately.

Negative:

- deterministic rules are incomplete and can miss paraphrases;
- conservative routing can over-refuse legitimate literature questions;
- prompt-injection resistance of real models remains probabilistic;
- the boundary is not clinical validation.

## Follow-up

Maintain adversarial safety fixtures, measure false positives/negatives by slice, add constrained decoding/output verification, and require domain-owner review before expanding task scope.
