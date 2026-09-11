from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_ICD_STRICT_TABLE = "mimic_icd10_note_dataset_2017_2019_strict"
DEFAULT_LOCAL_LEGAL_STRICT_TABLE = "federal_sentencing_strict_docintel_script"
DEFAULT_LOCAL_ACCEPTANCE_TABLE = "federal_sentencing_acceptance_of_responsibility"
DEFAULT_LOCAL_SENTENCING_YEAR_TABLE = "federal_sentencing_docket_sentencing_year_map"
DEFAULT_LOCAL_FINAL_LEGAL_DATASET_TABLE = "federal_sentencing_legal_final_dataset_approved"
DEFAULT_LOCAL_CASE_SOURCE_TABLE = "federal_sentencing_case_source"
_DATASETS: dict[str, pd.DataFrame] = {}


def resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def infer_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return "csv"
    if suffix == ".json":
        return "json"
    return "parquet"


def read_dataframe(*, path: Path, format_hint: str | None = None) -> pd.DataFrame:
    normalized_format = (format_hint or infer_format(path)).strip().lower()
    if normalized_format == "csv":
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        return pd.read_csv(path, sep=delimiter)
    if normalized_format == "json":
        return pd.read_json(path)
    return pd.read_parquet(path)


def register_dataframe(name: str, dataframe: pd.DataFrame) -> str:
    _DATASETS[name] = dataframe.copy()
    return name


def get_dataframe(name: str) -> pd.DataFrame:
    try:
        return _DATASETS[name]
    except KeyError as exc:
        raise RuntimeError(f"Dataset {name!r} is not registered.") from exc


def dataset_exists(name: str) -> bool:
    return name in _DATASETS


def register_dataset_from_path(
    *,
    table_name: str,
    path_value: str,
    description: str,
    logger: Any | None = None,
    format_hint: str | None = None,
) -> str:
    path = resolve_path(path_value)
    if not path.exists():
        raise RuntimeError(f"Missing {description} path: {path}")

    dataframe = read_dataframe(path=path, format_hint=format_hint)
    register_dataframe(table_name, dataframe)
    if logger is not None:
        logger.info("Registered %s as local dataset %s", path, table_name)
    return table_name


def ensure_table_available(
    *,
    table_name: str,
    description: str,
    path_flag: str,
) -> str:
    if dataset_exists(table_name):
        return table_name
    raise RuntimeError(
        f"{description} dataset {table_name!r} was not loaded. "
        f"Pass {path_flag} with a local CSV/Parquet path."
    )