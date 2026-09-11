from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .config import PROJECT_ROOT, first_non_empty
from standalone_data import (
    DEFAULT_LOCAL_ACCEPTANCE_TABLE,
    DEFAULT_LOCAL_FINAL_LEGAL_DATASET_TABLE,
    DEFAULT_LOCAL_LEGAL_STRICT_TABLE,
    DEFAULT_LOCAL_SENTENCING_YEAR_TABLE,
    dataset_exists,
    get_dataframe,
    register_dataframe,
)


DEFAULT_STRICT_TABLE = DEFAULT_LOCAL_LEGAL_STRICT_TABLE
DEFAULT_ACCEPTANCE_TABLE = DEFAULT_LOCAL_ACCEPTANCE_TABLE
DEFAULT_SENTENCING_YEAR_TABLE = DEFAULT_LOCAL_SENTENCING_YEAR_TABLE
DEFAULT_FINAL_LEGAL_DATASET_TABLE = DEFAULT_LOCAL_FINAL_LEGAL_DATASET_TABLE
DEFAULT_MODEL_NAME = "openai:gpt-5"


def load_runtime_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def resolve_legal_prompts_dir() -> Path:
    return PROJECT_ROOT / "baselines" / "legal_rag" / "prompts"


def resolve_strict_table() -> str:
    load_runtime_env()
    return (
        first_non_empty(
            os.environ.get("LEGAL_STRICT_TABLE"),
            os.environ.get("FEDERAL_SENTENCING_STRICT_TABLE"),
            os.environ.get("STRICT_TABLE"),
            DEFAULT_STRICT_TABLE,
        )
        or DEFAULT_STRICT_TABLE
    )


def resolve_acceptance_table() -> str:
    load_runtime_env()
    return (
        first_non_empty(
            os.environ.get("FEDERAL_SENTENCING_ACCEPTANCE_TABLE"),
            os.environ.get("ACCEPTANCE_TABLE"),
            DEFAULT_ACCEPTANCE_TABLE,
        )
        or DEFAULT_ACCEPTANCE_TABLE
    )


def resolve_sentencing_year_table() -> str:
    load_runtime_env()
    return (
        first_non_empty(
            os.environ.get("FEDERAL_SENTENCING_YEAR_TABLE"),
            os.environ.get("LEGAL_SENTENCING_YEAR_TABLE"),
            os.environ.get("SENTENCING_YEAR_TABLE"),
            DEFAULT_SENTENCING_YEAR_TABLE,
        )
        or DEFAULT_SENTENCING_YEAR_TABLE
    )


def resolve_final_legal_dataset_table() -> str:
    load_runtime_env()
    return (
        first_non_empty(
            os.environ.get("LEGAL_FINAL_DATASET_TABLE"),
            os.environ.get("FEDERAL_SENTENCING_FINAL_DATASET_TABLE"),
            os.environ.get("FINAL_LEGAL_DATASET_TABLE"),
            DEFAULT_FINAL_LEGAL_DATASET_TABLE,
        )
        or DEFAULT_FINAL_LEGAL_DATASET_TABLE
    )


def load_sentencing_year_lookup(
    docket_ids: list[str],
    table_name: str | None = None,
    logger: Any | None = None,
) -> dict[str, dict[str, Any]]:
    normalized_table_name = str(table_name or resolve_sentencing_year_table()).strip()
    normalized_docket_ids = [str(docket_id).strip() for docket_id in docket_ids if str(docket_id).strip()]
    if not normalized_docket_ids:
        return {}

    if not dataset_exists(normalized_table_name):
        if logger is not None:
            logger.warning(
                "Sentencing year dataset %s is not loaded; continuing without year lookup.",
                normalized_table_name,
            )
        return {}

    year_df = get_dataframe(normalized_table_name)
    available_columns = set(year_df.columns)
    required_columns = {"docket_id", "sentencing_year"}
    missing_columns = sorted(required_columns - available_columns)
    if missing_columns:
        raise RuntimeError(
            f"Table {normalized_table_name} is missing required column(s): {missing_columns}"
        )

    selected_columns = ["docket_id", "sentencing_year"]
    for optional_column in [
        "year_lookup_status",
        "selected_document_id",
        "selected_date_filed",
        "sentencing_memo_doc_count",
        "source_document_count",
        "candidate_years_json",
        "sentencing_memo_years_json",
    ]:
        if optional_column in available_columns:
            selected_columns.append(optional_column)

    selected_df = year_df[selected_columns].copy()
    selected_df["lookup_docket_id"] = selected_df["docket_id"].map(lambda value: str(value).strip())
    selected_df = selected_df[selected_df["lookup_docket_id"].isin(normalized_docket_ids)]
    rows = selected_df.astype(object).where(selected_df.notna(), None).to_dict(orient="records")

    return {
        str(row.get("lookup_docket_id") or "").strip(): row
        for row in rows
        if str(row.get("lookup_docket_id") or "").strip()
    }


def prepare_federal_sentencing_source_table(
    strict_table: str,
    acceptance_table: str | None = None,
    temp_view_name: str = "federal_sentencing_case_source",
    logger: Any | None = None,
) -> tuple[str, str | None]:
    normalized_acceptance_table = str(acceptance_table or "").strip()
    if not normalized_acceptance_table or normalized_acceptance_table.lower() in {"none", "null", "false", "off", "disabled"}:
        return strict_table, None

    if not dataset_exists(normalized_acceptance_table):
        if logger is not None:
            logger.warning(
                "Acceptance table %s does not exist; continuing without acceptance inputs.",
                normalized_acceptance_table,
            )
        return strict_table, None

    strict_df = get_dataframe(strict_table).copy()
    strict_columns = list(strict_df.columns)

    acceptance_source_df = get_dataframe(normalized_acceptance_table)
    acceptance_columns = set(acceptance_source_df.columns)
    required_acceptance_columns = {"year", "docket_id", "acceptance_of_responsibility"}
    missing_acceptance_columns = sorted(required_acceptance_columns - acceptance_columns)
    if missing_acceptance_columns:
        raise RuntimeError(
            f"Table {normalized_acceptance_table} is missing required column(s): {missing_acceptance_columns}"
        )

    acceptance_projection = ["year", "docket_id", "acceptance_of_responsibility"]
    acceptance_renames = {"acceptance_of_responsibility": "_acceptance_override"}
    for source_name, target_name in [
        ("classification_status", "acceptance_classification_status"),
        ("classification_reason", "acceptance_classification_reason"),
        ("evidence_snippets_json", "acceptance_evidence_snippets_json"),
        ("error", "acceptance_error"),
    ]:
        if source_name in acceptance_columns:
            acceptance_projection.append(source_name)
            acceptance_renames[source_name] = target_name

    strict_df["_year_key"] = strict_df["year"].map(lambda value: str(value).strip())
    strict_df["_docket_key"] = strict_df["docket_id"].map(lambda value: str(value).strip())
    acceptance_df = acceptance_source_df[acceptance_projection].rename(columns=acceptance_renames).copy()
    acceptance_df["_year_key"] = acceptance_df["year"].map(lambda value: str(value).strip())
    acceptance_df["_docket_key"] = acceptance_df["docket_id"].map(lambda value: str(value).strip())
    acceptance_df = acceptance_df.drop(columns=["year", "docket_id"]).drop_duplicates(
        ["_year_key", "_docket_key"]
    )

    augmented_df = strict_df.merge(acceptance_df, on=["_year_key", "_docket_key"], how="left")
    if "acceptance_of_responsibility" in strict_columns:
        augmented_df["acceptance_of_responsibility"] = augmented_df["_acceptance_override"].combine_first(
            augmented_df["acceptance_of_responsibility"]
        )
        augmented_df = augmented_df.drop(columns=["_acceptance_override"])
    else:
        augmented_df = augmented_df.rename(columns={"_acceptance_override": "acceptance_of_responsibility"})
    augmented_df = augmented_df.drop(columns=["_year_key", "_docket_key"])
    register_dataframe(temp_view_name, augmented_df)

    if logger is not None:
        logger.info(
            "Using acceptance inputs from %s via dataset %s",
            normalized_acceptance_table,
            temp_view_name,
        )

    return temp_view_name, normalized_acceptance_table


def resolve_model_name() -> str:
    load_runtime_env()
    return (
        first_non_empty(
            os.environ.get("LEGAL_MODEL_NAME"),
            os.environ.get("OPENAI_CHAT_MODEL"),
            os.environ.get("MODEL_NAME"),
            DEFAULT_MODEL_NAME,
        )
        or DEFAULT_MODEL_NAME
    )
