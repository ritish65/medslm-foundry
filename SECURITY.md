# Security Policy

## Reporting a vulnerability

Do not open a public issue for suspected security vulnerabilities. Report privately through the repository owner's configured security-contact channel. Include affected commit/version, reproduction steps, impact, and whether sensitive data may be involved. Do not include real PHI, secrets, or third-party private data in a report.

## Supported versions

This repository is currently pre-1.0 portfolio/reference software. Security fixes are applied to the main branch only. Production adopters must pin and review their own deployment artifacts.

## Security expectations

MedSLM Foundry is not approved for autonomous clinical care or real PHI processing. Before any sensitive deployment, complete organization-specific threat modeling, privacy/regulatory review, dependency/container scanning, artifact signing, penetration testing, incident-response planning, and clinical safety validation.

See `docs/threat-model.md` for the detailed asset, trust-boundary, abuse-case, and hardening analysis.
