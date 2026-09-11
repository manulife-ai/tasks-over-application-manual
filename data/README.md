# Data Layout

This directory separates distributable TAM artifacts from restricted inputs that must be reconstructed locally.

- `final-approved-200/`: approved 200-case legal benchmark.
- `reference-manuals/`: public ICD and legal manuals plus ICD cohort-filtering addenda.
- `mimic/`: local destination for the reconstructed restricted ICD cohort and build summary.

The legal directory contains the complete approved benchmark.

Do not commit raw MIMIC tables or reconstructed patient records. Run `python scripts/reproduce/validate_inputs.py` before evaluation.