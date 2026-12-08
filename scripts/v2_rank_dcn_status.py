"""CLI for v2-s4-m2: where phase A of DCNv2 stands, and its gate report (on the laptop).

    bash infra/operate.sh v2-download-records states/s4m2-dcn
    uv run python scripts/v2_rank_dcn_status.py [--records <results folder>]

Walks the parts with the downloaded tables (hmrec.ranking.dcn_plan) and prints the runnable
parts; once the parts it needs are finished, prints the gate report's tables
(hmrec.ranking.dcn_report) next to m1's committed tables (results/v2_s4_m1/) and m0's baselines
(results/v2_s4_m0/baselines_labels.csv). Reads no label and writes nothing.

Exit code 0: the status is printed.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.dcn_plan import resolve
from hmrec.ranking.dcn_records import DcnBook, finished_parts, load_dcn_book, ref_run_name
from hmrec.ranking.dcn_report import (
    blend_rows,
    comparison_rows,
    cost_per_week,
    dcn_rows,
    differences,
    markdown,
    overlap_means,
    seed_spread,
)
from hmrec.ranking.dcn_settings import DcnSettings, load_dcn_settings
from hmrec.ranking.search_records import load_book
from hmrec.ranking.search_settings import load_search_settings

LOGGER = get_logger("scripts.v2_rank_dcn_status")
DEFAULT_RECORDS = Path("artifacts/v2_cloud/states/s4m2-dcn/results")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Where phase A of DCNv2 stands.")
    parser.add_argument("--records", type=Path, default=None,
                        help="the downloaded results folder of m2's state")  # fmt: skip
    return parser.parse_args()


def log_report(book: DcnBook, settings: DcnSettings, slices: tuple[str, ...]) -> None:
    """Log the gate report's tables (only once the ref parts, lgb600 and gate are finished)."""
    project = get_paths()
    m1 = load_book(project.project_root / "results" / "v2_s4_m1")
    baselines = project.project_root / "results" / "v2_s4_m0" / "baselines_labels.csv"
    targets = settings.parts["gate"].targets
    rows = dcn_rows(book, settings, slices)
    others = comparison_rows((book, m1), settings, slices, baselines)
    LOGGER.info("MAP@12 after each epoch, and the other arms:\n%s",
                markdown([*rows, *others], slices, targets))  # fmt: skip
    spread, relative = seed_spread(book, settings)
    LOGGER.info("seed spread after epoch %d: %.6f (%.4f%%)", settings.training.epochs, spread,
                100 * relative)  # fmt: skip
    last = [row for row in rows if row.name.endswith(f"epoch {settings.training.epochs}")]
    for other in others:
        for name, values in differences(last, other).items():
            text = ", ".join(f"{value:+.2%}" for value in values)
            LOGGER.info("%s relative to %s (pooled, %s): %s", name, other.name,
                        ", ".join(targets), text)  # fmt: skip
    for seed in settings.training.seeds:
        cost = cost_per_week(book, ref_run_name(seed), targets, settings.training.epochs)
        LOGGER.info("cost per week of one model, DCNv2 seed %d: %.4f USD", seed, cost)
    blends = blend_rows(book, settings, slices)
    LOGGER.info("the preliminary blend:\n%s", markdown([row for row, _ in blends], slices, targets))
    for row, diffs in blends:
        LOGGER.info("%s minus the better single arm: %s", row.name,
                    ", ".join(f"{value:+.6f}" for value in diffs))  # fmt: skip
    for seed, (mean, identical) in overlap_means(book, settings).items():
        LOGGER.info("Top-12 overlap with seed %d: %.3f articles a query, %.2f%% identical", seed,
                    mean, 100 * identical)  # fmt: skip


def main() -> int:
    """Print where phase A stands, and the gate report once it can."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_dcn_settings(project.ranking_dcn_file)
    slices = load_search_settings(project.ranking_search_file).measure.slices
    records = args.records or project.project_root / DEFAULT_RECORDS
    status = resolve(settings, finished_parts(records))
    LOGGER.info("finished: %s", ", ".join(status.finished) or "-")
    LOGGER.info("stage %s; runnable now: %s", status.stage, ", ".join(status.runnable) or "-")
    if status.is_finished:
        log_report(load_dcn_book(records), settings, slices)
    return 0


if __name__ == "__main__":
    sys.exit(main())
