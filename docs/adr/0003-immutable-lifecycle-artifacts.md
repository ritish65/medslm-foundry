# ADR 0003: Immutable lifecycle artifacts and hash-linked provenance

## Status

Accepted

## Context

Model claims are difficult to reproduce when notebooks, data snapshots, training configuration, evaluation reports, and deployed artifacts drift independently. Regressed behavior is often impossible to investigate after the fact.

## Decision

Represent lifecycle state as immutable versioned artifacts:

- dataset manifests with source/config/split hashes;
- frozen benchmark integrity hashes;
- experiment records with config hash, hardware, metrics, cost, and failure mode;
- model artifact manifests with per-file SHA-256 and safety/license metadata;
- JSON evaluation/regression reports linked to model/dataset versions.

Mutations create new versions rather than overwriting release evidence.

## Consequences

Positive:

- release lineage can be audited end-to-end;
- artifact tampering/corruption is detectable;
- regression comparisons have stable references;
- reports are portable without requiring a database.

Negative:

- hashes do not prove source authenticity or cryptographic signing;
- local artifact discipline depends on operators not mutating directories;
- large-scale production deployments still need artifact registries, signing, access control, and retention policies.

## Follow-up

Add signed artifacts/container provenance, SBOM generation, artifact-storage immutability, and policy-based admission control in deployment environments.
