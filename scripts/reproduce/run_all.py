from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "scripts" / "reproduce" / "run_tam_baseline.py"
VALIDATOR_PATH = REPO_ROOT / "scripts" / "reproduce" / "validate_inputs.py"
DEFAULT_ICD_DATASET = (
    REPO_ROOT / "data" / "mimic" / "mimic_icd10_note_dataset_2017_2019_strict.csv"
)
DEFAULT_LEGAL_DATASET = (
    REPO_ROOT / "data" / "final-approved-200" / "federal_sentencing_legal_final_dataset_approved.csv"
)
ICD_EXPERIMENTS = (
    "icd-single-pass-rag",
    "icd-agentic-rag",
    "icd-react-style-tool-use",
    "icd-deepagents",
)
LEGAL_EXPERIMENTS = (
    "legal-single-pass-rag",
    "legal-agentic-rag",
    "legal-react-style-tool-use",
    "legal-deepagents",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate inputs and run all TAM baseline/domain combinations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--icd-dataset-path", type=Path, default=DEFAULT_ICD_DATASET)
    parser.add_argument("--legal-final-dataset-csv", type=Path, default=DEFAULT_LEGAL_DATASET)
    parser.add_argument("--review-version", type=int, default=4)
    parser.add_argument("--skip-icd", action="store_true")
    parser.add_argument("--skip-legal", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print validation and evaluation commands without executing them.",
    )
    args = parser.parse_args(argv)
    if args.skip_icd and args.skip_legal:
        parser.error("--skip-icd and --skip-legal cannot be used together")
    return args


def resolve_input_path(path: Path) -> Path:
    return path.expanduser().resolve()


def run_command(command: list[str], *, dry_run: bool) -> int:
    print("$ " + subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return 0
    return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode


def build_validation_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(VALIDATOR_PATH),
        "--legal-dataset",
        str(resolve_input_path(args.legal_final_dataset_csv)),
    ]
    if not args.skip_icd:
        command.extend(["--icd-dataset", str(resolve_input_path(args.icd_dataset_path))])
    return command


def build_experiment_command(args: argparse.Namespace, experiment: str) -> list[str]:
    return [
        sys.executable,
        str(RUNNER_PATH),
        "--experiment",
        experiment,
        "--icd-dataset-path",
        str(resolve_input_path(args.icd_dataset_path)),
        "--legal-final-dataset-csv",
        str(resolve_input_path(args.legal_final_dataset_csv)),
        "--review-version",
        str(args.review_version),
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    experiments = [
        *(() if args.skip_icd else ICD_EXPERIMENTS),
        *(() if args.skip_legal else LEGAL_EXPERIMENTS),
    ]

    print("==> Validating inputs", flush=True)
    return_code = run_command(build_validation_command(args), dry_run=args.dry_run)
    if return_code != 0:
        print("Input validation failed.", file=sys.stderr)
        return return_code

    for position, experiment in enumerate(experiments, start=1):
        print(f"==> [{position}/{len(experiments)}] Running {experiment}", flush=True)
        return_code = run_command(
            build_experiment_command(args, experiment),
            dry_run=args.dry_run,
        )
        if return_code != 0:
            print(f"Baseline failed: {experiment}", file=sys.stderr)
            return return_code

    if args.dry_run:
        print(f"Dry run complete: {len(experiments)} baseline command(s).")
    else:
        print(f"Completed {len(experiments)} baseline run(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
