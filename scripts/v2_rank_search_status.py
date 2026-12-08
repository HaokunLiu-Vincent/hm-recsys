"""CLI for v2-s4-m1: where the search of the LightGBM ranker stands (on the laptop).

    bash infra/operate.sh v2-download-records states/s4m1-lgb
    uv run python scripts/v2_rank_search_status.py [--records <results folder>]

Walks the stages with the downloaded tables (hmrec.ranking.search_plan) and prints every stage's
decision, its comparisons and the parts that can run now. Reads no label and writes nothing.

Exit code 0: the status is printed.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.search_context import status_of
from hmrec.ranking.search_plan import SearchStatus
from hmrec.ranking.search_settings import load_search_settings

LOGGER = get_logger("scripts.v2_rank_search_status")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Where the LightGBM ranker's search stands.")
    parser.add_argument("--records", type=Path, default=None,
                        help="the downloaded results folder of m1's state")  # fmt: skip
    return parser.parse_args()


def log_status(status: SearchStatus) -> None:
    """Log every stage's outcome, notes and comparisons, then the runnable parts."""
    for report in status.reports:
        LOGGER.info("== %s: %s", report.stage, report.outcome)
        for note in report.notes:
            LOGGER.info("   note: %s", note)
        for row in report.rows:
            LOGGER.info("   %s vs %s: %+.6f (%+.4f%%, margin %.6f), %s weeks better, %s: %s",
                        row["candidate"], row["reference"], float(row["difference"]),
                        100 * float(row["relative_difference"]), float(row["margin"]),
                        row["weeks_better"], row["outcome"], row["why"])  # fmt: skip
    if status.stop:
        LOGGER.info("== STOP: %s", status.stop)
    LOGGER.info("== runnable now:")
    for part in status.runnable:
        runs = ", ".join(f"{spec.name} {spec.config.plain()}" for spec in part.runs)
        LOGGER.info("   %s (targets %s): %s", part.name, " ".join(part.targets), runs or "-")
    if status.finished:
        LOGGER.info("== the search is finished")


def main() -> int:
    """Print where the search stands."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_search_settings(project.ranking_search_file)
    records = args.records or project.artifacts_root / "v2_cloud" / settings.state / "results"
    log_status(status_of(settings, load_selection_rule(project.selection_rule_file), records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
