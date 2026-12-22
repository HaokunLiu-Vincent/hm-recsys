"""CLI for stage 6 (v2-s6-m2): the service of v2's answers against its release (laptop only).

docs/mlops_v2.md §14.2, the last row. First the release's serving form is downloaded to a folder
OUTSIDE the repository, then the service is asked through the operator's series of questions
(infra/operate.sh v2-ask), which reads the address and the token once per check:

    bash infra/operate.sh v2-download-serving states/s6m2-pipeline <release id> <absolute folder>
    uv run python scripts/v2_service_check.py --serving <that folder> --release <release id> \
        --ranker blend|lightgbm --known 100 --unknown 5 --seed 42 --out results/v2_s6_m3

It writes service_check.csv (a row a question) and service_check_times.csv (one row: the rate) into
the --out folder; neither holds a customer id (hmrec.tick_v2.service_check). Loading the form
checks the sha256 of each of its files. Exit code 0: every answer held.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.csv_records import append_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.serving_set import load_serving_set
from hmrec.tick_v2.service_check import (
    CHECK_COLUMNS,
    TIMES_COLUMNS,
    ServiceSession,
    check_service,
    expected_answers,
    times_row,
)

LOGGER = get_logger("scripts.v2_service_check")
ASK_COMMAND = ("bash", "infra/operate.sh", "v2-ask")
CHECK_TABLE, TIMES_TABLE = "service_check.csv", "service_check_times.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Check the service of v2's answers.")
    parser.add_argument("--serving", type=Path, required=True, help="the downloaded form")
    parser.add_argument("--release", required=True, help="the release the pointer names")
    parser.add_argument("--ranker", required=True, choices=("blend", "lightgbm"))
    parser.add_argument("--known", type=int, default=100, help="customers of the form asked")
    parser.add_argument("--unknown", type=int, default=5, help="unknown ids asked")
    parser.add_argument("--seed", type=int, default=42, help="the sample's seed")
    parser.add_argument("--service", default="pipeline", help="the service asked (v2-ask)")
    parser.add_argument("--out", type=Path, required=True, help="the two tables' folder")
    return parser.parse_args()


def main() -> int:
    """Ask, compare, write the two tables; 0 if every answer held."""
    args = parse_args()
    setup_logging(logging.INFO)
    tables = (args.out / CHECK_TABLE, args.out / TIMES_TABLE)
    for table in tables:
        if table.exists():
            raise FileExistsError(f"{table} exists: a check is written once")
    serving = load_serving_set(args.serving)
    answers = expected_answers(serving, args.known, args.unknown, args.seed)
    with ServiceSession((*ASK_COMMAND, args.service)) as session:
        rows = check_service(answers, session.ask, {"id": args.release, "ranker": args.ranker})
    times = times_row(rows, args.release)
    append_rows(tables[0], CHECK_COLUMNS, rows)
    append_rows(tables[1], TIMES_COLUMNS, [times])
    LOGGER.info("%s questions, %s failed; first answer after %s s, then %s questions a second; "
                "the tables are in %s", times["questions"], times["failed"],
                times["first_answer_seconds"], times["questions_per_second"], args.out)  # fmt: skip
    return 1 if times["failed"] != "0" else 0


if __name__ == "__main__":
    sys.exit(main())
