"""CLI for v2-s4-m2: where phase B of DCNv2 stands, its decisions and its report (on the laptop).

    bash infra/operate.sh v2-download-records states/s4m2-dcn
    uv run python scripts/v2_rank_dcn_search_status.py [--records <results folder>]

Walks the parts with the downloaded tables (hmrec.ranking.dcn_search_plan) and prints the runnable
parts and every decision made so far; then the report's tables (hmrec.ranking.dcn_search_report)
for every candidate that ran. Reads no label and writes nothing.

Exit code 0: the status is printed.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.dcn_report import markdown
from hmrec.ranking.dcn_search_plan import resolve
from hmrec.ranking.dcn_search_records import load_search_book
from hmrec.ranking.dcn_search_report import (
    blend_rows,
    cost_row,
    epoch_rows,
    highest_blend,
    lgb600_value,
    mean_row,
    overlap_mean,
    ran_candidates,
    seed_rows,
)
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.search_settings import load_search_settings

LOGGER = get_logger("scripts.v2_rank_dcn_search_status")
DEFAULT_RECORDS = Path("artifacts/v2_cloud/states/s4m2-dcn/results")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Where phase B of DCNv2 stands.")
    parser.add_argument("--records", type=Path, default=None,
                        help="the downloaded results folder of m2's state")  # fmt: skip
    return parser.parse_args()


def main() -> int:
    """Print the walk, the decisions and the report's tables."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    rule = load_selection_rule(project.selection_rule_file)
    settings = load_dcn_search_settings(project.ranking_dcn_search_file, project.project_root, rule)
    slices = load_search_settings(project.ranking_search_file).measure.slices
    book = load_search_book(args.records or project.project_root / DEFAULT_RECORDS)
    status = resolve(settings, book, rule)
    LOGGER.info("group %s; runnable %s; finished %s", status.group, list(status.runnable),
                list(status.finished))  # fmt: skip
    for row in status.decisions.rows:
        LOGGER.info("decision %s", row)
    if status.decisions.c_detail:
        LOGGER.info("rule D4: %s", status.decisions.c_detail)
    targets = tuple(settings.phase_a.targets)
    ran = ran_candidates(settings, book, status.decisions)
    rows = [row for item in ran for row in [mean_row(book, item, targets, slices),
                                            *seed_rows(book, item, targets, slices)]]  # fmt: skip
    LOGGER.info("the candidates after their last epoch:\n%s", markdown(rows, slices, targets))
    for item in ran:
        LOGGER.info("%s epochs:\n%s", item.name, markdown(epoch_rows(book, item, targets), [],
                                                          targets))  # fmt: skip
        cost, parameters, seconds = cost_row(book, item, settings)
        LOGGER.info("%s: %.4f USD a week a model, %d parameters, %.1f s an epoch", item.name, cost,
                    parameters, seconds)  # fmt: skip
        blends = blend_rows(book, item, targets, slices)
        if blends:
            shared, identical = overlap_mean(book, item, settings)
            LOGGER.info("%s blends (shared Top-12 %.2f, identical %.4f):\n%s", item.name, shared,
                        identical, markdown(blends, slices, targets))  # fmt: skip
    for key, row in sorted(book.ids.items()):
        LOGGER.info("ids %s: %s", key, row)
    best = highest_blend(book, ran, targets)
    if best is not None:
        lgb = lgb600_value(book, settings)
        LOGGER.info("highest mean blend: %s %.6f (S2-f1 at 600: %.6f)", best.name, best.pooled,
                    lgb.pooled)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
