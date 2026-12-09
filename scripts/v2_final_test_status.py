"""CLI for v2-s5-m0 on the laptop: the walk of the parts from the downloaded records.

    bash infra/operate.sh v2-download-records states/s5m0-test
    uv run python scripts/v2_final_test_status.py

Prints the finished parts, the parts runnable now and whether the rehearsal of the evaluation
passed, from the tables of m0's state copied to artifacts/v2_cloud/states/s5m0-test/results/.
Reads no label and computes nothing of a T week.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.data.folds import load_fold_manifest
from hmrec.final_test.plan import status_of
from hmrec.final_test.settings import load_final_test_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_final_test_status")
REHEARSAL_TABLE = "final_eval_rehearsal.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The walk of v2-s5-m0 from its records.")
    parser.add_argument("--results", type=Path, help="the downloaded results folder of m0's state")
    return parser.parse_args()


def main() -> int:
    """Print the walk."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    manifest = load_fold_manifest(project.fold_manifest_file)
    settings = load_final_test_settings(project.final_test_config_file, manifest,
                                        project.project_root)  # fmt: skip
    results = args.results or (project.project_root / "artifacts" / "v2_cloud" / settings.state
                               / "results")  # fmt: skip
    status = status_of(settings, results, results / REHEARSAL_TABLE)
    LOGGER.info("rehearsal passed %s; finished %s", status.rehearsal_passed, list(status.finished))
    LOGGER.info("runnable now: %s", list(status.runnable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
