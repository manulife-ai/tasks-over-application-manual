# Script Overview

These are the supported command-line entry points for reconstructing data, indexing manuals, and evaluating TAM baselines.

- `mimic/build_mimic_icd10_dataset_2017_2019.py`: streams the four credentialed MIMIC source CSVs through temporary SQLite and writes the strict ICD cohort CSV.
- `reproduce/validate_inputs.py`: checks the included legal release and reconstructed ICD cohort.
- `run_icd_chunking.py`: parses the included ICD manuals and builds a local or Azure vector index.
- `run_legal_chunking.py`: parses the included legal manuals and builds a local or Azure vector index.
- `reproduce/run_tam_baseline.py`: registers local pandas inputs and runs one of the eight paper baselines.
- `reproduce/run_all.py`: validates inputs and runs all eight baseline/domain combinations on Windows, macOS, or Linux.
- `evaluate_*.py`: lower-level evaluator entry points used by the wrapper.

Start with the root README. Run `python scripts/reproduce/run_tam_baseline.py --experiment EXPERIMENT_ID -- --help` for evaluator-specific options.