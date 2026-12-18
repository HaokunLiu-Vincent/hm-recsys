"""CLI for stage 6 (v2-s6-m2): the service of v2's answers against its release (laptop only).

docs/mlops_v2.md §14.2, the last row. First the release's serving form is downloaded to a folder
OUTSIDE the repository, then the service is asked through the operator's call:

    bash infra/operate.sh v2-download-serving states/s6m2-pipeline <release id> <absolute folder>
    uv run python scripts/v2_service_check.py --serving <that folder> --release <release id> \
        --ranker blend|lightgbm --known 100 --unknown 5 --seed 42 \
        --out results/v2_s6_m2/service_check.csv

The table holds no customer id (hmrec.tick_v2.service_check). Exit code 0: every answer held.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from hmrec.csv_records import append_row
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.serving_set import load_serving_set
from hmrec.tick_v2.service_check import CHECK_COLUMNS, check_service, expected_answers

LOGGER = get_logger("scripts.v2_service_check")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Check the service of v2's answers.")
    parser.add_argument("--serving", type=Path, required=True, help="the downloaded form")
    parser.add_argument("--release", required=True, help="the release the pointer names")
    parser.add_argument("--ranker", required=True, choices=("blend", "lightgbm"))
    parser.add_argument("--known", type=int, default=100, help="customers of the form asked")
    parser.add_argument("--unknown", type=int, default=5, help="unknown ids asked")
    parser.add_argument("--seed", type=int, default=42, help="the sample's seed")
    parser.add_argument("--out", type=Path, required=True, help="the table (no customer id)")
    return parser.parse_args()


def ask(path: str) -> str:
    """One call of the service of v2 through infra/operate.sh v2-call (the operator's token)."""
    result = subprocess.run(["bash", "infra/operate.sh", "v2-call", path], check=True,
                            capture_output=True, text=True)  # fmt: skip
    return result.stdout.strip()


def main() -> int:
    """Ask, compare, write the table; 0 if every answer held."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists: a check is written once")
    serving = load_serving_set(args.serving)
    answers = expected_answers(serving, args.known, args.unknown, args.seed)
    rows = check_service(answers, ask, {"id": args.release, "ranker": args.ranker})
    for row in rows:
        append_row(args.out, CHECK_COLUMNS, row)
    failed = sum(row["passed"] != "True" for row in rows)
    LOGGER.info("%d requests, %d failed; the table is %s", len(rows), failed, args.out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
