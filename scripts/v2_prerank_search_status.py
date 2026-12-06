"""CLI for v2-s3-m1: where the pre-ranker's search stands, on the laptop (no job, no label).

    bash infra/operate.sh v2-download-records states/s3m1-search
    uv run python scripts/v2_prerank_search_status.py

Reads the search's tables downloaded from its state (artifacts/v2_cloud/states/s3m1-search/
results/) and m0's sums (results/v2_s3_m0/baseline_sums_{week}.csv), walks the stages
(hmrec.preranking.search_plan.resolve) and prints every stage's runs, what it waits for, its
decision and its checks, and the runs that can start now with their machine types. It reads no
label and writes nothing. Loads neither torch nor lightgbm.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.preranking.search_context import load_settings, status_from
from hmrec.preranking.search_plan import GROUP_STAGE, NeuralConfig, SearchStatus
from hmrec.preranking.settings import load_prerank_settings

LOGGER = get_logger("scripts.v2_prerank_search_status")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Where the search stands (v2-s3-m1).")
    parser.add_argument("--records", type=Path, default=None,
                        help="the downloaded results folder of the state")  # fmt: skip
    return parser.parse_args()


def log_status(status: SearchStatus, machines: tuple[str, str]) -> None:
    """Log every stage's report and the runnable runs."""
    for report in status.reports:
        LOGGER.info("== %s: %s", report.stage, report.decision or "waiting")
        LOGGER.info("   runs: %s", " ".join(report.runs))
        if report.waiting:
            LOGGER.info("   waiting for: %s", " ".join(report.waiting))
        for note in report.notes:
            LOGGER.info("   note: %s", note)
        for check in report.checks:
            LOGGER.info("   %s vs %s: %+.6f (margin %.6f), %d weeks better, %s", check.candidate,
                        check.reference, check.difference, check.margin, check.weeks_better,
                        "beats" if check.beats else "does not beat")  # fmt: skip
    lightgbm, neural = machines
    if any(run.stage == GROUP_STAGE for run in status.runnable):
        LOGGER.info("== %s runs as one job per target week: %s-F1 ... %s-F4 (%s)", GROUP_STAGE,
                    GROUP_STAGE, GROUP_STAGE, neural)  # fmt: skip
    LOGGER.info("== runnable now:")
    for run in status.runnable:
        neural_run = isinstance(run.config, NeuralConfig) or run.arm != "lightgbm"
        machine = neural if neural_run else lightgbm
        LOGGER.info("   %s (%s, %s): %s", run.name, run.stage, machine, run.config)


def main() -> int:
    """Print where the search stands."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_settings(project)
    records = args.records or project.artifacts_root / "v2_cloud" / settings.state / "results"
    stored = load_prerank_settings(project.preranking_config_file).sampling.negatives_per_positive
    status = status_from((settings, load_selection_rule(project.selection_rule_file)),
                         (records, project.results_root / "v2_s3_m0"), stored)  # fmt: skip
    log_status(status, (settings.lightgbm.machine, settings.cold_mlp.machine))
    return 0


if __name__ == "__main__":
    sys.exit(main())
