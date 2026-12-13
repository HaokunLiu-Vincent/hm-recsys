"""CLI for v2-s5-m2 on the laptop: the walk of the parts from the downloaded records.

    bash infra/operate.sh v2-download-records states/s5m2-kaggle
    uv run python scripts/v2_kaggle_status.py

Prints the finished parts and the parts runnable now, from the tables of m2's state copied to
artifacts/v2_cloud/states/s5m2-kaggle/results/, and whether the plan check after shard K01 is
recorded (results/v2_s5_m2/plan_checks.csv): the other shards are submitted only after it.
Reads no label.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.final_test.records import finished_parts
from hmrec.kaggle.plan import resolve
from hmrec.kaggle.settings import load_kaggle_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_kaggle_status")
PLAN_CHECKS = Path("results") / "v2_s5_m2" / "plan_checks.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The walk of v2-s5-m2 from its records.")
    parser.add_argument("--results", type=Path, help="the downloaded results folder of m2's state")
    return parser.parse_args()


def main() -> int:
    """Print the walk."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_kaggle_settings(project.kaggle_config_file, project.project_root)
    results = args.results or (
        project.project_root / "artifacts" / "v2_cloud" / settings.state / "results"
    )
    status = resolve(settings, finished_parts(results))
    LOGGER.info("finished %s", list(status.finished))
    LOGGER.info("runnable now: %s", list(status.runnable))
    checked = (project.project_root / PLAN_CHECKS).exists()
    LOGGER.info("plan check after K01 recorded: %s (the other shards wait for it)", checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
