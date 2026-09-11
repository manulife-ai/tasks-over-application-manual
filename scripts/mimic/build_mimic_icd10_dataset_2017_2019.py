from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_MIMIC_ROOT_PLACEHOLDER = Path("PUT_PATH_TO_MIMIC_IV_ROOT_HERE")
DEFAULT_ADMISSIONS_PATH = DEFAULT_MIMIC_ROOT_PLACEHOLDER / "hosp" / "admissions.csv.gz"
DEFAULT_DIAGNOSES_PATH = DEFAULT_MIMIC_ROOT_PLACEHOLDER / "hosp" / "diagnoses_icd.csv.gz"
DEFAULT_PATIENTS_PATH = DEFAULT_MIMIC_ROOT_PLACEHOLDER / "hosp" / "patients.csv.gz"
DEFAULT_NOTES_PATH = DEFAULT_MIMIC_ROOT_PLACEHOLDER / "note" / "discharge.csv.gz"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "mimic" / "mimic_icd10_note_dataset_2017_2019_strict.csv"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "data" / "mimic" / "mimic_icd10_note_dataset_2017_2019_strict_summary.json"
DEFAULT_ADDENDA_DIR = PROJECT_ROOT / "data" / "reference-manuals" / "ICD-addendums"
ADDENDA_FILENAMES = [
    "icd10cm_codes_addenda_2018.txt",
    "icd10cm_codes_addenda_2019.txt",
    "icd10cm_codes_addenda_2020.txt",
]
OUTPUT_FIELDS = [
    "hadm_id",
    "subject_id",
    "note_id",
    "input_text",
    "output_icd_codes",
    "dischtime",
    "real_discharge_year_min",
    "real_discharge_year_max",
]
BATCH_SIZE = 10_000
MISSING_NOTE_SEQUENCE = 2_147_483_647


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the strict 2017-2019 MIMIC ICD-10 discharge-note dataset as one CSV file "
            "using only the Python standard library."
        ),
        epilog=(
            "The script streams the source CSV files and uses a temporary local SQLite database. "
            "It requires no third-party Python packages."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--admissions-path", type=Path, default=DEFAULT_ADMISSIONS_PATH)
    parser.add_argument("--diagnoses-path", type=Path, default=DEFAULT_DIAGNOSES_PATH)
    parser.add_argument("--patients-path", type=Path, default=DEFAULT_PATIENTS_PATH)
    parser.add_argument("--notes-path", type=Path, default=DEFAULT_NOTES_PATH)
    parser.add_argument("--addenda-dir", type=Path, default=DEFAULT_ADDENDA_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="JSON file that records source releases, filtering rules, and row counts.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional parent directory for the temporary SQLite workspace.",
    )
    parser.add_argument("--mimic-iv-release", default="unspecified")
    parser.add_argument("--mimic-iv-note-release", default="unspecified")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500_000,
        help="Write progress to stderr after this many source rows; use 0 to disable.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output CSV or summary file.",
    )
    return parser.parse_args(argv)


def configure_csv_field_limit() -> None:
    field_limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(field_limit)
            return
        except OverflowError:
            field_limit //= 10


def require_source_file(file_path: Path, flag_name: str) -> Path:
    candidate = file_path.expanduser()
    if candidate.is_file():
        return candidate.resolve()
    raise SystemExit(
        f"Set --{flag_name} to your local MIMIC file. Replace the placeholder path "
        f"{file_path.as_posix()} with the actual file location."
    )


def open_text_file(file_path: Path) -> TextIO:
    if file_path.suffix.lower() == ".gz":
        return gzip.open(file_path, mode="rt", encoding="utf-8", newline="")
    return file_path.open(mode="r", encoding="utf-8", newline="")


def iter_csv_rows(file_path: Path, required_fields: set[str]) -> Iterator[tuple[int, dict[str, str]]]:
    with open_text_file(file_path) as handle:
        reader = csv.DictReader(handle)
        available_fields = set(reader.fieldnames or [])
        missing_fields = sorted(required_fields - available_fields)
        if missing_fields:
            raise ValueError(f"{file_path} is missing required column(s): {missing_fields}")
        for row_number, row in enumerate(reader, start=2):
            yield row_number, row


def normalize_code(code: object) -> str:
    return str(code or "").strip().replace(".", "").upper()


def extract_code_from_payload(payload: str) -> str:
    normalized_payload = str(payload or "").strip()
    if not normalized_payload:
        raise ValueError(f"Could not parse addenda payload: {payload!r}")
    return normalize_code(normalized_payload.split(None, 1)[0])


def load_ignore_codes(addenda_dir: Path) -> list[str]:
    touched_codes: set[str] = set()
    for filename in ADDENDA_FILENAMES:
        file_path = addenda_dir / filename
        if not file_path.is_file():
            raise SystemExit(f"Missing addenda file: {file_path}")
        pending_revise_from: str | None = None
        with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("Add:"):
                    touched_codes.add(extract_code_from_payload(line[len("Add:") :]))
                    continue
                if line.startswith("Delete:"):
                    touched_codes.add(extract_code_from_payload(line[len("Delete:") :]))
                    continue
                if line.startswith("Revise from:"):
                    pending_revise_from = extract_code_from_payload(line[len("Revise from:") :])
                    touched_codes.add(pending_revise_from)
                    continue
                if line.startswith("Revise to:"):
                    revise_to = extract_code_from_payload(line[len("Revise to:") :])
                    touched_codes.add(revise_to)
                    if pending_revise_from is not None and revise_to != pending_revise_from:
                        raise ValueError(
                            f"Mismatched revise pair in {file_path}: "
                            f"{pending_revise_from} vs {revise_to}"
                        )
                    pending_revise_from = None
        if pending_revise_from is not None:
            raise ValueError(f"Unclosed revise block in {file_path} for code {pending_revise_from}")
    return sorted(touched_codes)


def parse_required_int(value: object, *, field_name: str, file_path: Path, row_number: int) -> int:
    normalized = str(value or "").strip()
    try:
        return int(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer in {file_path} row {row_number}, field {field_name}: {value!r}"
        ) from exc


def parse_optional_int(value: object) -> int | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    try:
        return int(normalized)
    except ValueError:
        return None


def parse_timestamp(value: object) -> datetime | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    try:
        return datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        match = re.match(r"^(\d{4})-(\d{2})-(\d{2})", normalized)
        if match is None:
            return None
        try:
            return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None


def parse_anchor_year_group(value: object) -> tuple[int, int] | None:
    years = [int(year) for year in re.findall(r"\d{4}", str(value or ""))]
    if not years:
        return None
    return years[0], years[-1]


def maybe_log_progress(label: str, row_count: int, progress_every: int) -> None:
    if progress_every > 0 and row_count % progress_every == 0:
        print(f"{label}: processed {row_count:,} source rows", file=sys.stderr, flush=True)


def configure_database(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = FILE;
        PRAGMA cache_size = -131072;

        CREATE TABLE diagnoses (
            hadm_id INTEGER NOT NULL,
            seq_num INTEGER,
            source_order INTEGER NOT NULL,
            icd_code TEXT NOT NULL
        );

        CREATE TABLE excluded_admissions (
            hadm_id INTEGER PRIMARY KEY
        );

        CREATE TABLE cohort (
            hadm_id INTEGER PRIMARY KEY,
            subject_id INTEGER NOT NULL,
            dischtime TEXT NOT NULL,
            real_discharge_year_min INTEGER NOT NULL,
            real_discharge_year_max INTEGER NOT NULL
        );

        CREATE TABLE selected_notes (
            hadm_id INTEGER PRIMARY KEY,
            note_id TEXT NOT NULL,
            note_seq_sort INTEGER NOT NULL,
            charttime_sort TEXT NOT NULL,
            storetime_sort TEXT NOT NULL,
            source_order INTEGER NOT NULL,
            input_text TEXT NOT NULL
        );
        """
    )


def load_diagnoses(
    connection: sqlite3.Connection,
    diagnoses_path: Path,
    ignore_codes: set[str],
    progress_every: int,
) -> dict[str, int]:
    diagnosis_batch: list[tuple[int, int | None, int, str]] = []
    excluded_batch: set[int] = set()
    source_row_count = 0
    icd10_row_count = 0

    def flush() -> None:
        if diagnosis_batch:
            connection.executemany(
                "INSERT INTO diagnoses (hadm_id, seq_num, source_order, icd_code) VALUES (?, ?, ?, ?)",
                diagnosis_batch,
            )
            diagnosis_batch.clear()
        if excluded_batch:
            connection.executemany(
                "INSERT OR IGNORE INTO excluded_admissions (hadm_id) VALUES (?)",
                [(hadm_id,) for hadm_id in excluded_batch],
            )
            excluded_batch.clear()
        connection.commit()

    required_fields = {"hadm_id", "seq_num", "icd_code", "icd_version"}
    for row_number, row in iter_csv_rows(diagnoses_path, required_fields):
        source_row_count += 1
        maybe_log_progress("diagnoses", source_row_count, progress_every)
        if parse_optional_int(row.get("icd_version")) != 10:
            continue
        hadm_id = parse_required_int(
            row.get("hadm_id"), field_name="hadm_id", file_path=diagnoses_path, row_number=row_number
        )
        code = normalize_code(row.get("icd_code"))
        if not code:
            raise ValueError(f"Blank ICD-10 code in {diagnoses_path} row {row_number}")
        icd10_row_count += 1
        diagnosis_batch.append((hadm_id, parse_optional_int(row.get("seq_num")), icd10_row_count, code))
        if code in ignore_codes:
            excluded_batch.add(hadm_id)
        if len(diagnosis_batch) >= BATCH_SIZE:
            flush()
    flush()

    connection.execute(
        "CREATE INDEX diagnoses_hadm_order_idx ON diagnoses (hadm_id, seq_num, source_order)"
    )
    connection.commit()
    excluded_admission_count = int(
        connection.execute("SELECT COUNT(*) FROM excluded_admissions").fetchone()[0]
    )
    admissions_after_ignore_filter = int(
        connection.execute(
            """
            SELECT COUNT(DISTINCT diagnoses.hadm_id)
            FROM diagnoses
            LEFT JOIN excluded_admissions USING (hadm_id)
            WHERE excluded_admissions.hadm_id IS NULL
            """
        ).fetchone()[0]
    )
    return {
        "diagnosis_source_rows": source_row_count,
        "icd10_diagnosis_rows": icd10_row_count,
        "excluded_admissions": excluded_admission_count,
        "admissions_after_ignore_filter": admissions_after_ignore_filter,
    }


def load_patients(
    patients_path: Path,
    progress_every: int,
) -> tuple[dict[int, tuple[int, int, int]], dict[str, int]]:
    patients: dict[int, tuple[int, int, int]] = {}
    source_row_count = 0
    usable_row_count = 0
    required_fields = {"subject_id", "anchor_year", "anchor_year_group"}
    for row_number, row in iter_csv_rows(patients_path, required_fields):
        source_row_count += 1
        maybe_log_progress("patients", source_row_count, progress_every)
        anchor_group = parse_anchor_year_group(row.get("anchor_year_group"))
        anchor_year = parse_optional_int(row.get("anchor_year"))
        if anchor_group is None or anchor_year is None:
            continue
        subject_id = parse_required_int(
            row.get("subject_id"), field_name="subject_id", file_path=patients_path, row_number=row_number
        )
        patients[subject_id] = (anchor_year, anchor_group[0], anchor_group[1])
        usable_row_count += 1
    return patients, {
        "patient_source_rows": source_row_count,
        "usable_patient_rows": usable_row_count,
        "unique_usable_patients": len(patients),
    }


def load_cohort(
    connection: sqlite3.Connection,
    admissions_path: Path,
    patients: dict[int, tuple[int, int, int]],
    progress_every: int,
) -> dict[str, int]:
    cohort_batch: list[tuple[int, int, str, int, int]] = []
    source_row_count = 0
    strict_year_row_count = 0
    required_fields = {"subject_id", "hadm_id", "dischtime"}

    def flush() -> None:
        if cohort_batch:
            connection.executemany(
                """
                INSERT OR IGNORE INTO cohort (
                    hadm_id, subject_id, dischtime,
                    real_discharge_year_min, real_discharge_year_max
                ) VALUES (?, ?, ?, ?, ?)
                """,
                cohort_batch,
            )
            cohort_batch.clear()
            connection.commit()

    for row_number, row in iter_csv_rows(admissions_path, required_fields):
        source_row_count += 1
        maybe_log_progress("admissions", source_row_count, progress_every)
        subject_id = parse_required_int(
            row.get("subject_id"), field_name="subject_id", file_path=admissions_path, row_number=row_number
        )
        patient_anchor = patients.get(subject_id)
        discharge_time = parse_timestamp(row.get("dischtime"))
        if patient_anchor is None or discharge_time is None:
            continue
        anchor_year, anchor_group_start, anchor_group_end = patient_anchor
        year_offset = discharge_time.year - anchor_year
        real_year_min = anchor_group_start + year_offset
        real_year_max = anchor_group_end + year_offset
        if real_year_min < 2017 or real_year_max > 2019:
            continue
        hadm_id = parse_required_int(
            row.get("hadm_id"), field_name="hadm_id", file_path=admissions_path, row_number=row_number
        )
        strict_year_row_count += 1
        cohort_batch.append(
            (
                hadm_id,
                subject_id,
                discharge_time.isoformat(sep=" "),
                real_year_min,
                real_year_max,
            )
        )
        if len(cohort_batch) >= BATCH_SIZE:
            flush()
    flush()

    strict_year_admission_count = int(connection.execute("SELECT COUNT(*) FROM cohort").fetchone()[0])
    connection.execute(
        "DELETE FROM cohort WHERE hadm_id IN (SELECT hadm_id FROM excluded_admissions)"
    )
    connection.execute(
        "DELETE FROM cohort WHERE NOT EXISTS "
        "(SELECT 1 FROM diagnoses WHERE diagnoses.hadm_id = cohort.hadm_id)"
    )
    connection.commit()
    final_time_and_code_count = int(connection.execute("SELECT COUNT(*) FROM cohort").fetchone()[0])
    return {
        "admission_source_rows": source_row_count,
        "strict_year_rows_before_deduplication": strict_year_row_count,
        "strict_discharge_2017_2019": strict_year_admission_count,
        "admissions_after_strict_time_and_ignore_filter": final_time_and_code_count,
    }


def load_selected_notes(
    connection: sqlite3.Connection,
    notes_path: Path,
    progress_every: int,
) -> dict[str, int]:
    cohort_hadm_ids = {
        int(row[0]) for row in connection.execute("SELECT hadm_id FROM cohort")
    }
    note_batch: list[tuple[int, str, int, str, str, int, str]] = []
    source_row_count = 0
    matching_note_row_count = 0
    required_fields = {
        "note_id",
        "subject_id",
        "hadm_id",
        "note_seq",
        "charttime",
        "storetime",
        "text",
    }
    upsert_sql = """
        INSERT INTO selected_notes (
            hadm_id, note_id, note_seq_sort, charttime_sort,
            storetime_sort, source_order, input_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(hadm_id) DO UPDATE SET
            note_id = excluded.note_id,
            note_seq_sort = excluded.note_seq_sort,
            charttime_sort = excluded.charttime_sort,
            storetime_sort = excluded.storetime_sort,
            source_order = excluded.source_order,
            input_text = excluded.input_text
        WHERE (
            excluded.note_seq_sort,
            excluded.charttime_sort,
            excluded.storetime_sort,
            excluded.note_id,
            excluded.source_order
        ) < (
            selected_notes.note_seq_sort,
            selected_notes.charttime_sort,
            selected_notes.storetime_sort,
            selected_notes.note_id,
            selected_notes.source_order
        )
    """

    def flush() -> None:
        if note_batch:
            connection.executemany(upsert_sql, note_batch)
            note_batch.clear()
            connection.commit()

    for row_number, row in iter_csv_rows(notes_path, required_fields):
        source_row_count += 1
        maybe_log_progress("discharge notes", source_row_count, progress_every)
        hadm_id = parse_optional_int(row.get("hadm_id"))
        if hadm_id is None or hadm_id not in cohort_hadm_ids:
            continue
        note_id = str(row.get("note_id") or "").strip()
        if not note_id:
            raise ValueError(f"Blank note_id in {notes_path} row {row_number}")
        note_sequence = parse_optional_int(row.get("note_seq"))
        matching_note_row_count += 1
        note_batch.append(
            (
                hadm_id,
                note_id,
                note_sequence if note_sequence is not None else MISSING_NOTE_SEQUENCE,
                str(row.get("charttime") or "").strip(),
                str(row.get("storetime") or "").strip(),
                source_row_count,
                str(row.get("text") or ""),
            )
        )
        if len(note_batch) >= BATCH_SIZE:
            flush()
    flush()

    selected_note_count = int(connection.execute("SELECT COUNT(*) FROM selected_notes").fetchone()[0])
    cohort_admission_count = len(cohort_hadm_ids)
    return {
        "note_source_rows": source_row_count,
        "matching_discharge_note_rows": matching_note_row_count,
        "cohort_with_discharge_note": selected_note_count,
        "cohort_without_discharge_note": cohort_admission_count - selected_note_count,
    }


def write_output_csv(connection: sqlite3.Connection, output_csv: Path, overwrite: bool) -> int:
    output_csv = output_csv.expanduser()
    if output_csv.exists() and not overwrite:
        raise SystemExit(f"Output already exists: {output_csv}. Pass --overwrite to replace it.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_csv.with_name(f"{output_csv.name}.tmp")
    temporary_output.unlink(missing_ok=True)

    query = """
        SELECT
            cohort.hadm_id,
            cohort.subject_id,
            selected_notes.note_id,
            selected_notes.input_text,
            cohort.dischtime,
            cohort.real_discharge_year_min,
            cohort.real_discharge_year_max,
            diagnoses.icd_code
        FROM cohort
        INNER JOIN selected_notes USING (hadm_id)
        INNER JOIN diagnoses USING (hadm_id)
        ORDER BY cohort.hadm_id, diagnoses.seq_num, diagnoses.source_order
    """

    output_row_count = 0
    current_hadm_id: int | None = None
    current_record: tuple[object, ...] | None = None
    current_codes: list[str] = []

    def write_current(writer: csv.DictWriter) -> None:
        nonlocal output_row_count
        if current_record is None:
            return
        writer.writerow(
            {
                "hadm_id": current_record[0],
                "subject_id": current_record[1],
                "note_id": current_record[2],
                "input_text": current_record[3],
                "output_icd_codes": json.dumps(current_codes, separators=(",", ":")),
                "dischtime": current_record[4],
                "real_discharge_year_min": current_record[5],
                "real_discharge_year_max": current_record[6],
            }
        )
        output_row_count += 1

    try:
        with temporary_output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
            writer.writeheader()
            for record in connection.execute(query):
                hadm_id = int(record[0])
                if current_hadm_id is not None and hadm_id != current_hadm_id:
                    write_current(writer)
                    current_codes = []
                current_hadm_id = hadm_id
                current_record = record
                current_codes.append(str(record[7]))
            write_current(writer)
        temporary_output.replace(output_csv)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise
    return output_row_count


def ensure_writable_target(file_path: Path | None, overwrite: bool) -> None:
    if file_path is None:
        return
    if file_path.exists() and not overwrite:
        raise SystemExit(f"Output already exists: {file_path}. Pass --overwrite to replace it.")


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    configure_csv_field_limit()
    admissions_path = require_source_file(args.admissions_path, "admissions-path")
    diagnoses_path = require_source_file(args.diagnoses_path, "diagnoses-path")
    patients_path = require_source_file(args.patients_path, "patients-path")
    notes_path = require_source_file(args.notes_path, "notes-path")
    addenda_dir = args.addenda_dir.expanduser().resolve()
    output_csv = args.output_csv.expanduser().resolve()
    summary_path = args.summary_path.expanduser().resolve() if args.summary_path else None
    work_dir = args.work_dir.expanduser().resolve() if args.work_dir else None

    ensure_writable_target(output_csv, args.overwrite)
    ensure_writable_target(summary_path, args.overwrite)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)

    ignore_codes = load_ignore_codes(addenda_dir)
    with tempfile.TemporaryDirectory(prefix="tam-icd-build-", dir=work_dir) as temporary_directory:
        database_path = Path(temporary_directory) / "build.sqlite3"
        with closing(sqlite3.connect(database_path)) as connection, connection:
            configure_database(connection)
            diagnosis_counts = load_diagnoses(
                connection,
                diagnoses_path,
                set(ignore_codes),
                args.progress_every,
            )
            patients, patient_counts = load_patients(patients_path, args.progress_every)
            cohort_counts = load_cohort(
                connection,
                admissions_path,
                patients,
                args.progress_every,
            )
            del patients
            note_counts = load_selected_notes(connection, notes_path, args.progress_every)
            final_row_count = write_output_csv(connection, output_csv, args.overwrite)

    summary: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_file": output_csv.name,
        "output_format": "csv",
        "output_icd_codes_encoding": "JSON array stored in one CSV field",
        "mimic_iv_release": args.mimic_iv_release,
        "mimic_iv_note_release": args.mimic_iv_note_release,
        "source_filenames": {
            "admissions": admissions_path.name,
            "diagnoses_icd": diagnoses_path.name,
            "patients": patients_path.name,
            "discharge_notes": notes_path.name,
        },
        "ignore_code_count": len(ignore_codes),
        "counts": {
            **diagnosis_counts,
            **patient_counts,
            **cohort_counts,
            **note_counts,
            "final_rows": final_row_count,
            "unique_hadm_id_count": final_row_count,
        },
        "final_columns": OUTPUT_FIELDS,
        "note_selection_rule": (
            "For admissions with multiple discharge-note rows, choose the lowest note_seq, "
            "then earliest charttime, earliest storetime, lexicographically smallest note_id, "
            "and earliest source row."
        ),
        "filtering_rule_sentence": (
            "Start from all MIMIC ICD-10 admissions, exclude any admission if any assigned "
            "diagnosis code appears in the 2018-2020 ICD-10-CM addenda, keep only admissions "
            "whose deidentified discharge-year range is fully within 2017-2019, and retain one "
            "discharge-note-backed row per surviving admission."
        ),
    }
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_dataset(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())