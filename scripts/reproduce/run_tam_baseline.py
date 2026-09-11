from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from standalone_data import get_dataframe, read_dataframe, register_dataframe


DEFAULT_ICD_DATASET_PATH = REPO_ROOT / "data" / "mimic" / "mimic_icd10_note_dataset_2017_2019_strict.csv"
DEFAULT_LEGAL_FINAL_DATASET_CSV = (
    REPO_ROOT / "data" / "final-approved-200" / "federal_sentencing_legal_final_dataset_approved.csv"
)
DEFAULT_REVIEW_VERSION = 4
DEFAULT_ICD_VIEW_NAME = "tam_icd_strict_local"
DEFAULT_LEGAL_DATASET_VIEW_NAME = "tam_legal_final_dataset_local"
DEFAULT_LEGAL_YEAR_VIEW_NAME = "tam_legal_sentencing_years_local"
DEFAULT_LEGAL_REVIEW_VIEW_NAME = "tam_legal_review_dataset_local"
DEFAULT_LEGAL_CASE_SOURCE_VIEW_NAME = "tam_legal_case_source_local"

EXPERIMENTS: dict[str, dict[str, str]] = {
    "icd-single-pass-rag": {
        "script": "scripts/evaluate_icd_rag.py",
        "kind": "icd",
        "paper_label": "Single-pass RAG",
    },
    "icd-agentic-rag": {
        "script": "scripts/evaluate_icd_agentic_rag.py",
        "kind": "icd",
        "paper_label": "Agentic RAG",
    },
    "icd-react-style-tool-use": {
        "script": "scripts/evaluate_icd_react_v2.py",
        "kind": "icd",
        "paper_label": "ReAct-style tool use",
    },
    "icd-deepagents": {
        "script": "scripts/evaluate_icd_deepagents.py",
        "kind": "icd",
        "paper_label": "Deep Agents skills",
    },
    "legal-single-pass-rag": {
        "script": "scripts/evaluate_legal_rag.py",
        "kind": "legal_final",
        "paper_label": "Single-pass RAG",
    },
    "legal-agentic-rag": {
        "script": "scripts/evaluate_legal_agentic_rag.py",
        "kind": "legal_final",
        "paper_label": "Agentic RAG",
    },
    "legal-react-style-tool-use": {
        "script": "scripts/evaluate_legal_react_v2_on_review_dataset.py",
        "kind": "legal_review",
        "paper_label": "ReAct-style tool use",
    },
    "legal-deepagents": {
        "script": "scripts/evaluate_legal_deepagents.py",
        "kind": "legal_final",
        "paper_label": "Deep Agents skills",
    },
}


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run one TAM paper baseline using the standalone evaluators vendored into this repository."
        ),
        epilog=(
            "Forward any evaluator-specific arguments after --. Example: "
            "python scripts/reproduce/run_tam_baseline.py --experiment icd-single-pass-rag "
            "-- --limit 25"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument(
        "--icd-dataset-path",
        type=Path,
        default=DEFAULT_ICD_DATASET_PATH,
        help="Local CSV or Parquet dataset produced by the MIMIC ICD build helper.",
    )
    parser.add_argument(
        "--legal-final-dataset-csv",
        type=Path,
        default=DEFAULT_LEGAL_FINAL_DATASET_CSV,
        help="Released legal benchmark CSV with docket_id, input, output, and sentencing_year columns.",
    )
    parser.add_argument(
        "--review-version",
        type=int,
        default=DEFAULT_REVIEW_VERSION,
        help="Review version injected when synthesizing the legal review-dataset view locally.",
    )
    parser.add_argument("--icd-view-name", default=DEFAULT_ICD_VIEW_NAME)
    parser.add_argument("--legal-dataset-view-name", default=DEFAULT_LEGAL_DATASET_VIEW_NAME)
    parser.add_argument("--legal-year-view-name", default=DEFAULT_LEGAL_YEAR_VIEW_NAME)
    parser.add_argument("--legal-review-view-name", default=DEFAULT_LEGAL_REVIEW_VIEW_NAME)
    parser.add_argument("--legal-case-source-view-name", default=DEFAULT_LEGAL_CASE_SOURCE_VIEW_NAME)
    args, forwarded_args = parser.parse_known_args(argv)
    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]
    return args, forwarded_args


def require_existing_path(path: Path, description: str) -> Path:
    candidate = path.expanduser()
    if not candidate.exists():
        raise SystemExit(f"Missing {description}: {candidate}")
    return candidate.resolve()


def forwarded_has_option(forwarded_args: list[str], option_names: list[str]) -> bool:
    for token in forwarded_args:
        for option_name in option_names:
            if token == option_name or token.startswith(f"{option_name}="):
                return True
    return False


def append_option_if_missing(
    forwarded_args: list[str],
    option_names: list[str],
    option_name: str,
    option_value: str,
) -> list[str]:
    if forwarded_has_option(forwarded_args, option_names):
        return forwarded_args
    return [*forwarded_args, option_name, option_value]


def resolve_column_name(columns: list[object], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def register_icd_dataset(dataset_path: Path, dataset_name: str) -> None:
    resolved_path = require_existing_path(dataset_path, "ICD dataset")
    dataset_df = read_dataframe(path=resolved_path)
    required_columns = {"hadm_id", "subject_id", "note_id", "input_text", "output_icd_codes"}
    missing_columns = sorted(required_columns - set(dataset_df.columns))
    if missing_columns:
        raise SystemExit(f"ICD dataset is missing required column(s): {missing_columns}")
    register_dataframe(dataset_name, dataset_df)


def register_legal_final_dataset(csv_path: Path, dataset_name: str) -> None:
    resolved_csv = require_existing_path(csv_path, "approved legal CSV")
    dataset_df = pd.read_csv(resolved_csv)
    docket_column = resolve_column_name(list(dataset_df.columns), ["docket_id"])
    input_column = resolve_column_name(dataset_df.columns, ["input", "input_case_facts_text"])
    output_column = resolve_column_name(dataset_df.columns, ["output", "ground_truth_offense_level"])
    year_column = resolve_column_name(dataset_df.columns, ["sentencing_year", "guideline_year", "year"])
    if docket_column is None or input_column is None or output_column is None or year_column is None:
        raise SystemExit(
            "Approved legal CSV must contain docket_id, input, output, and sentencing_year "
            "columns or compatible aliases."
        )

    normalized_df = dataset_df[[docket_column, input_column, output_column, year_column]].rename(
        columns={
            docket_column: "docket_id",
            input_column: "input",
            output_column: "output",
            year_column: "sentencing_year",
        }
    )
    normalized_df["docket_id"] = pd.to_numeric(normalized_df["docket_id"], errors="coerce").astype("Int64")
    normalized_df["sentencing_year"] = pd.to_numeric(
        normalized_df["sentencing_year"], errors="coerce"
    ).astype("Int64")
    normalized_df = normalized_df.dropna(
        subset=["docket_id", "input", "output", "sentencing_year"]
    ).drop_duplicates("docket_id")
    register_dataframe(dataset_name, normalized_df)


def register_legal_year_dataset(source_dataset_name: str, year_dataset_name: str) -> None:
    year_df = get_dataframe(source_dataset_name)[["docket_id", "sentencing_year"]].copy()
    year_df["year_lookup_status"] = "included_benchmark"
    register_dataframe(year_dataset_name, year_df)


def register_legal_review_dataset(
    *,
    dataset_name: str,
    year_dataset_name: str,
    review_dataset_name: str,
    review_version: int,
) -> None:
    review_df = get_dataframe(dataset_name).merge(
        get_dataframe(year_dataset_name), on="docket_id", how="inner"
    )
    review_df["input_case_fact_count"] = review_df["input"].map(
        lambda text: sum(bool(line.strip()) for line in str(text).replace("\r", "").split("\n"))
    )
    review_df = review_df.rename(
        columns={
            "sentencing_year": "guideline_year",
            "input": "input_case_facts_text",
            "output": "ground_truth_offense_level",
        }
    )
    review_df["ground_truth_offense_level"] = pd.to_numeric(
        review_df["ground_truth_offense_level"], errors="coerce"
    ).astype("Int64")
    review_df["queue_label"] = "approved_release"
    review_df["approved"] = True
    review_df["review_decision"] = "approved"
    review_df["review_version"] = int(review_version)
    review_df["source_run_id"] = "approved_release_csv"
    review_df = review_df.dropna(subset=["ground_truth_offense_level"])
    register_dataframe(review_dataset_name, review_df)


def register_legal_case_source_dataset(
    *, dataset_name: str, year_dataset_name: str, case_source_dataset_name: str
) -> None:
    case_source_df = get_dataframe(dataset_name)[["docket_id", "input", "output"]].merge(
        get_dataframe(year_dataset_name)[["docket_id", "sentencing_year"]],
        on="docket_id",
        how="inner",
    ).rename(
        columns={
            "sentencing_year": "year",
            "input": "case_facts_summary",
            "output": "offense_level_total",
        }
    )
    case_source_df["government_sm_doc_id"] = None
    case_source_df["acceptance_of_responsibility"] = None
    register_dataframe(case_source_dataset_name, case_source_df)


def load_script_module(script_relative_path: str):
    script_path = REPO_ROOT / script_relative_path
    if not script_path.is_file():
        raise SystemExit(f"Evaluator script not found: {script_path}")
    module_name = f"tam_repro_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load evaluator module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def prepare_forwarded_args(
    args: argparse.Namespace,
    forwarded_args: list[str],
) -> list[str]:
    experiment = EXPERIMENTS[args.experiment]
    kind = experiment["kind"]
    prepared_args = list(forwarded_args)

    if kind == "icd":
        if not forwarded_has_option(prepared_args, ["--strict-table"]):
            register_icd_dataset(args.icd_dataset_path, args.icd_view_name)
            prepared_args = append_option_if_missing(
                prepared_args,
                ["--strict-table"],
                "--strict-table",
                args.icd_view_name,
            )
        return prepared_args

    if kind == "legal_final":
        is_deepagents = args.experiment == "legal-deepagents"
        dataset_options = ["--dataset-table"] if is_deepagents else ["--dataset-table", "--strict-table"]
        has_dataset_table = forwarded_has_option(prepared_args, dataset_options)
        has_year_table = forwarded_has_option(prepared_args, ["--sentencing-year-table"])
        if not has_dataset_table:
            register_legal_final_dataset(args.legal_final_dataset_csv, args.legal_dataset_view_name)
            prepared_args = append_option_if_missing(
                prepared_args,
                ["--dataset-table", "--strict-table"],
                "--dataset-table",
                args.legal_dataset_view_name,
            )
        if not has_year_table:
            if has_dataset_table:
                raise SystemExit(
                    "When forwarding a custom legal dataset table, also pass "
                    "--sentencing-year-table to the evaluator."
                )
            register_legal_year_dataset(args.legal_dataset_view_name, args.legal_year_view_name)
            prepared_args = append_option_if_missing(
                prepared_args,
                ["--sentencing-year-table"],
                "--sentencing-year-table",
                args.legal_year_view_name,
            )
        if is_deepagents and not forwarded_has_option(prepared_args, ["--strict-table"]):
            register_legal_case_source_dataset(
                dataset_name=args.legal_dataset_view_name,
                year_dataset_name=args.legal_year_view_name,
                case_source_dataset_name=args.legal_case_source_view_name,
            )
            prepared_args = append_option_if_missing(
                prepared_args,
                ["--strict-table"],
                "--strict-table",
                args.legal_case_source_view_name,
            )
        if is_deepagents and not forwarded_has_option(
            prepared_args, ["--supported-ussg-years-only"]
        ):
            prepared_args.append("--supported-ussg-years-only")
        return prepared_args

    has_review_table = forwarded_has_option(prepared_args, ["--final-dataset-table"])
    has_case_source = forwarded_has_option(prepared_args, ["--case-source-table", "--strict-table"])
    has_year_table = forwarded_has_option(prepared_args, ["--sentencing-year-table"])

    if not has_review_table or not has_case_source or not has_year_table:
        register_legal_final_dataset(args.legal_final_dataset_csv, args.legal_dataset_view_name)
        register_legal_year_dataset(args.legal_dataset_view_name, args.legal_year_view_name)

    if not has_review_table:
        register_legal_review_dataset(
            dataset_name=args.legal_dataset_view_name,
            year_dataset_name=args.legal_year_view_name,
            review_dataset_name=args.legal_review_view_name,
            review_version=args.review_version,
        )
        prepared_args = append_option_if_missing(
            prepared_args,
            ["--final-dataset-table"],
            "--final-dataset-table",
            args.legal_review_view_name,
        )

    if not has_case_source:
        register_legal_case_source_dataset(
            dataset_name=args.legal_dataset_view_name,
            year_dataset_name=args.legal_year_view_name,
            case_source_dataset_name=args.legal_case_source_view_name,
        )
        prepared_args = append_option_if_missing(
            prepared_args,
            ["--case-source-table", "--strict-table"],
            "--case-source-table",
            args.legal_case_source_view_name,
        )

    if not has_year_table:
        prepared_args = append_option_if_missing(
            prepared_args,
            ["--sentencing-year-table"],
            "--sentencing-year-table",
            args.legal_year_view_name,
        )

    prepared_args = append_option_if_missing(
        prepared_args,
        ["--review-version"],
        "--review-version",
        str(args.review_version),
    )
    if not forwarded_has_option(prepared_args, ["--supported-ussg-years-only"]):
        prepared_args.append("--supported-ussg-years-only")
    return prepared_args


def main(argv: list[str] | None = None) -> int:
    args, forwarded_args = parse_args(argv)

    experiment = EXPERIMENTS[args.experiment]
    if forwarded_has_option(forwarded_args, ["-h", "--help"]):
        evaluator_module = load_script_module(experiment["script"])
        try:
            evaluator_module.main(["--help"])
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0

    prepared_args = prepare_forwarded_args(args, forwarded_args)
    evaluator_module = load_script_module(experiment["script"])

    print(
        f"Running {args.experiment} ({experiment['paper_label']}) via {experiment['script']}",
        flush=True,
    )
    print(f"Evaluator arguments: {prepared_args}", flush=True)

    result = evaluator_module.main(prepared_args)
    if result is None:
        return 0
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())