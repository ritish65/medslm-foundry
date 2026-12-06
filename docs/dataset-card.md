# Dataset Card Template and Demo Dataset Notes

> `build_dataset` generates a release-specific `dataset_card.md` inside each dataset artifact directory. This document explains required governance fields and describes the bundled demo fixture.

## Demo fixture status

The bundled `data/demo` and `data/evals` rows are synthetic. They exist to exercise pipeline mechanics, API contracts, and deterministic CI behavior. They are not medically representative and must not be used to train or validate a clinical model.

## Required dataset details

- Dataset name/version: `<name>/<version>`
- Creation date and preprocessing version: `<date>/<version>`
- Source snapshot hash: `<sha256>`
- Config hash: `<sha256>`
- Split hashes: `<train>/<validation>/<test>`
- Owners and contact: `<team>`
- License inventory: `<per-source licenses>`
- Synthetic/restricted flags: `<yes/no>`

## Source and provenance

For every source document record:

- origin/source name;
- URL or stable identifier where available;
- license and redistribution/commercial-use permissions;
- retrieval/publication dates;
- synthetic status;
- transformation metadata.

External sources require human legal/license review. The pipeline records license declarations but cannot determine whether use is permissible.

## Collection and preprocessing

Document:

- source queries/inclusion criteria;
- extraction method;
- normalization operations;
- boilerplate removal;
- quality-filter thresholds and rejection counts;
- PHI/PII screening categories and redaction counts;
- exact/near duplicate removal;
- train/eval decontamination method and matches;
- split seed/fractions;
- instruction formatting and skipped unlabeled rows.

## Uses

Appropriate:

- engineering regression tests;
- demonstration of lifecycle contracts;
- development of extraction/evaluation infrastructure using synthetic/public examples.

Inappropriate:

- clinical validation;
- real patient-care decision support;
- privacy-sensitive training without governance;
- claims of representative biomedical coverage.

## Distribution and representation limitations

Describe topic, specialty, population, language, publication period, care-setting, geographic, and evidence-type distribution. Small curated public corpora often overrepresent open-access literature, English text, common conditions, and high-resource populations.

## Privacy

Regex redaction is not de-identification certification. Real clinical text requires expert review, formal de-identification methodology, access controls, data-use agreements, and legal compliance. Do not commit real PHI to this repository.

## Benchmark decontamination

Document exact/normalized/shingle overlap methods, thresholds, removed train records, and residual risks. Paraphrased or derivative benchmark content may remain even when overlap is absent.

## Maintenance

Dataset versions are immutable. Corrections require a new version, changelog, regenerated manifest, downstream training/evaluation rerun, and explicit deprecation of unsafe prior versions.
