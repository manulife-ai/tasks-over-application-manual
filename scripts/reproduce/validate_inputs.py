from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEGAL_DATASET = (
    REPO_ROOT / "data" / "final-approved-200" / "federal_sentencing_legal_final_dataset_approved.csv"
)
EXPECTED_ICD_ROWS = 38_332
EXPECTED_LEGAL_ROWS = 200
ICD_REQUIRED_COLUMNS = {
    "hadm_id",
    "subject_id",
    "note_id",
    "input_text",
    "output_icd_codes",
    "dischtime",
    "real_discharge_year_min",
    "real_discharge_year_max",
}
LEGAL_MANUAL_YEARS = set(range(2021, 2026))


class ValidationError(ValueError):
    pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate local TAM evaluation inputs before running a baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--icd-dataset",
        type=Path,
        default=None,
        help="Optional reconstructed ICD cohort CSV or Parquet file.",
    )
    parser.add_argument(
        "--legal-dataset",
        type=Path,
        default=DEFAULT_LEGAL_DATASET,
        help="Released legal benchmark CSV or Parquet file.",
    )
    parser.add_argument("--expected-icd-rows", type=int, default=EXPECTED_ICD_ROWS)
    parser.add_argument("--expected-legal-rows", type=int, default=EXPECTED_LEGAL_ROWS)
    return parser.parse_args(argv)


def read_dataframe(path: Path) -> pd.DataFrame:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValidationError(f"Input file does not exist: {resolved}")
    suffix = resolved.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(resolved)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(resolved)
    raise ValidationError(f"Unsupported input format for {resolved}; use CSV or Parquet.")


def resolve_column(columns: list[object], candidates: list[str]) -> str | None:
    normalized = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    return None


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValidationError(f"{label} is missing required column(s): {missing}")


def normalize_docket_ids(values: pd.Series, label: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        raise ValidationError(f"{label} contains missing or non-numeric docket_id values.")
    if (numeric % 1 != 0).any():
        raise ValidationError(f"{label} contains non-integer docket_id values.")
    return numeric.astype("int64")


def validate_icd_dataset(path: Path, expected_rows: int) -> None:
    frame = read_dataframe(path)
    require_columns(frame, ICD_REQUIRED_COLUMNS, "ICD dataset")
    if len(frame) != expected_rows:
        raise ValidationError(
            f"ICD dataset has {len(frame):,} rows; expected {expected_rows:,} eligible encounters."
        )

    required_non_null = ["hadm_id", "subject_id", "note_id", "input_text", "output_icd_codes"]
    if frame[required_non_null].isna().any().any():
        raise ValidationError("ICD dataset contains null identifiers, notes, or targets.")
    if frame["hadm_id"].duplicated().any():
        raise ValidationError("ICD dataset contains duplicate hadm_id values.")
    if frame["note_id"].astype(str).duplicated().any():
        raise ValidationError("ICD dataset contains duplicate note_id values.")
    if frame["input_text"].astype(str).str.strip().eq("").any():
        raise ValidationError("ICD dataset contains empty discharge notes.")

    minimum_year = pd.to_numeric(frame["real_discharge_year_min"], errors="coerce")
    maximum_year = pd.to_numeric(frame["real_discharge_year_max"], errors="coerce")
    if minimum_year.isna().any() or maximum_year.isna().any():
        raise ValidationError("ICD dataset contains invalid reconstructed year bounds.")
    if (minimum_year < 2017).any() or (maximum_year > 2019).any() or (minimum_year > maximum_year).any():
        raise ValidationError("ICD reconstructed year bounds must lie entirely within 2017-2019.")

    for row_number, raw_codes in enumerate(frame["output_icd_codes"], start=2):
        try:
            codes = json.loads(str(raw_codes))
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"ICD output_icd_codes is not valid JSON at CSV row {row_number}."
            ) from exc
        if not isinstance(codes, list) or not codes:
            raise ValidationError(f"ICD target must be a non-empty JSON list at CSV row {row_number}.")
        if any(not isinstance(code, str) or not code or code != code.strip().upper() or "." in code for code in codes):
            raise ValidationError(f"ICD target has a non-normalized code at CSV row {row_number}.")

    print(f"[OK] ICD cohort: {len(frame):,} rows, required schema, strict years, normalized targets")


def validate_legal_dataset(path: Path, expected_rows: int) -> None:
    frame = read_dataframe(path)
    docket_column = resolve_column(list(frame.columns), ["docket_id"])
    input_column = resolve_column(list(frame.columns), ["input", "input_case_facts_text"])
    output_column = resolve_column(list(frame.columns), ["output", "ground_truth_offense_level"])
    year_column = resolve_column(list(frame.columns), ["sentencing_year", "guideline_year", "year"])
    if docket_column is None or input_column is None or output_column is None or year_column is None:
        raise ValidationError(
            "Legal dataset must contain docket_id, input, output, and sentencing_year columns "
            "or compatible aliases."
        )
    if len(frame) != expected_rows:
        raise ValidationError(f"Legal dataset has {len(frame):,} rows; expected {expected_rows:,} rows.")

    docket_ids = normalize_docket_ids(frame[docket_column], "Legal dataset")
    if docket_ids.duplicated().any():
        raise ValidationError("Legal dataset contains duplicate docket_id values.")
    if frame[input_column].isna().any() or frame[input_column].astype(str).str.strip().eq("").any():
        raise ValidationError("Legal dataset contains missing or empty case facts.")
    targets = pd.to_numeric(frame[output_column], errors="coerce")
    if targets.isna().any() or (targets % 1 != 0).any():
        raise ValidationError("Legal dataset contains missing or non-integer offense-level targets.")
    if not targets.between(2, 44).all():
        raise ValidationError("Legal offense-level targets must lie between 2 and 44.")

    years = pd.to_numeric(frame[year_column], errors="coerce")
    if years.isna().any() or (years % 1 != 0).any():
        raise ValidationError("Legal dataset contains missing or non-integer sentencing years.")
    unsupported_years = sorted(set(years.astype(int)) - LEGAL_MANUAL_YEARS)

    print(f"[OK] Legal release: {len(frame):,} unique cases with complete targets and years")
    if unsupported_years:
        print(
            "[INFO] Manual-navigation baselines skip years without complete bundled editions: "
            f"{unsupported_years}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_legal_dataset(args.legal_dataset, args.expected_legal_rows)

        if args.icd_dataset is None:
            print("[SKIP] ICD cohort: pass --icd-dataset to validate a restricted local reconstruction")
        else:
            validate_icd_dataset(args.icd_dataset, args.expected_icd_rows)
    except (OSError, ValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("All selected input checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
