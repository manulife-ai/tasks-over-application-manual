# Approved Legal Benchmark

This directory contains the 200 human-reviewed federal-sentencing cases used by TAM.

`federal_sentencing_legal_final_dataset_approved.csv` has:

- 200 rows;
- unique, non-null `docket_id` values;
- non-empty case facts in `input`;
- integer approved total offense levels from 2 through 44 in `output`;
- the applicable `sentencing_year` for each case.

Validate the included benchmark with:

```console
python scripts/reproduce/validate_inputs.py
```