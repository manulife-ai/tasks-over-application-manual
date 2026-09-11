# MIMIC Scripts

`build_mimic_icd10_dataset_2017_2019.py` reconstructs the paper's eligible ICD cohort from authorized local MIMIC-IV and MIMIC-IV-Note CSV files.

The builder uses streaming CSV reads and temporary SQLite storage. It writes `data/mimic/mimic_icd10_note_dataset_2017_2019_strict.csv` and a JSON build summary by default. It excludes admissions containing codes touched by the included 2018-2020 ICD addenda and enforces the strict reconstructed 2017-2019 year window.

Follow the [root reproduction guide](../../README.md#32-icd-data) for source access, the build command, and validation.