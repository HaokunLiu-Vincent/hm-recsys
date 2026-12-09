"""CLI for v2-s4-m3: where m3 stands and its report's tables (on the laptop).

    bash infra/operate.sh v2-download-records states/s4m3-final
    uv run python scripts/v2_rank_final_status.py [--records <m3's results>] [--m2 <m2's results>]

Walks the parts with the downloaded tables (hmrec.ranking.final_plan) and prints the runnable
parts and the decision of the added DCNv2 runs; then, where the tables exist, the diagnostic runs
against S2-f1 (hmrec.ranking.final_report), the seed spread at 600 trees, and the Top-12 overlaps.
Reads no label and writes nothing.

Exit code 0: the status is printed.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.final_plan import resolve
from hmrec.ranking.final_records import finished_parts, load_final_book
from hmrec.ranking.final_report import (
    comparison_lines,
    curve,
    diagnostic,
    overlap_means,
    read_csv,
    seed_spread,
)
from hmrec.ranking.final_settings import load_final_settings

LOGGER = get_logger("scripts.v2_rank_final_status")
DEFAULT_RECORDS = Path("artifacts/v2_cloud/states/s4m3-final/results")
DEFAULT_M2 = Path("artifacts/v2_cloud/states/s4m2-dcn/results")
M1_RESULTS = Path("results/v2_s4_m1")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Where v2-s4-m3 stands.")
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--m2", type=Path, default=DEFAULT_M2)
    return parser.parse_args()


def log_lightgbm(records: Path, run_name: str) -> None:
    """The diagnostic runs against S2-f1 and the seed spread at 600 trees, where they exist."""
    s2f1 = curve(read_csv(M1_RESULTS / f"search_sums_{run_name}.csv"), run_name)
    for name in ("diag-f012", "diag-f013"):
        path = records / f"search_sums_{name}.csv"
        if path.exists():
            lines = comparison_lines(diagnostic(curve(read_csv(path), name), s2f1))
            LOGGER.info("%s against %s:\n%s", name, run_name, "\n".join(lines))
    seeds = [s2f1[600]]
    for seed in (43, 44):
        path = records / f"search_sums_seed{seed}.csv"
        if path.exists():
            seeds.append(curve(read_csv(path), f"{run_name}-seed{seed}")[600])
    if len(seeds) == 3:
        spread, relative = seed_spread(seeds)
        pooled = [round(value.pooled, 6) for value in seeds]
        LOGGER.info("%s at 600 trees: %s; spread %.6f (%.3f%%)", run_name, pooled, spread,
                    100 * relative)  # fmt: skip


def main() -> int:
    """Print the walk, the decision and the report's tables."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    rule = load_selection_rule(project.selection_rule_file)
    settings = load_final_settings(project.ranking_final_file, project.project_root, rule)
    book = load_final_book(args.m2, args.records)
    lock_exists = (project.project_root / settings.lock.file).exists()
    status = resolve(settings, finished_parts(args.records), book, (rule, lock_exists))
    LOGGER.info("stopped %s; runnable %s; finished %s", status.stopped, list(status.runnable),
                list(status.finished))  # fmt: skip
    for item in (*status.checks, *([status.reported] if status.reported else [])):
        LOGGER.info("%s against %s: %+.6f (margin %.6f), weeks %d, beats %s", item.candidate,
                    item.reference, item.difference, item.margin, item.weeks_better,
                    item.beats)  # fmt: skip
    log_lightgbm(args.records, settings.sources["lightgbm"].run)
    overlap = args.records / "final_overlap_arms.csv"
    if overlap.exists():
        for order, (shared, identical) in sorted(overlap_means(read_csv(overlap)).items()):
            LOGGER.info("overlap %s: %.2f shared, %.4f identical", order, shared, identical)
    return 0


if __name__ == "__main__":
    sys.exit(main())
