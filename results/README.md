# Reported Benchmark Results

`paper_results.csv` is the machine-readable form of the combined ICD and legal results reported in the paper.

| Field | Description |
| --- | --- |
| `baseline` | Baseline name used in the paper. |
| `icd_experiment_id` | Stable identifier for the ICD implementation. |
| `legal_experiment_id` | Stable identifier for the legal implementation. |
| `icd_exact_match` | Fraction of cases with an exact predicted ICD code set. |
| `icd_precision` | Mean per-case ICD code precision. |
| `icd_recall` | Mean per-case ICD code recall. |
| `icd_primary_diagnosis_accuracy` | Fraction with the correct first diagnosis code. |
| `legal_exact_match` | Fraction with the exact target offense level. |
| `legal_mean_absolute_error` | Mean absolute error in offense-level points. |
| `result_source` | Source of the aggregate values. |

These values are reference results, not outputs generated during repository setup. See the root README for the limits on exact reruns.
