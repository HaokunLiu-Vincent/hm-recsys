"""CLI for v2-s5-m3 on the laptop: the walk of the parts from the downloaded records.

    bash infra/operate.sh v2-download-records states/s5m3-depth
    uv run python scripts/v2_depth_status.py

Prints the finished parts and the parts runnable now, from the tables of m3's state copied to
artifacts/v2_cloud/states/s5m3-depth/results/. Reads no label.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.data.folds import load_fold_manifest
from hmrec.depth_followup.plan import status_of
from hmrec.depth_followup.settings import load_depth_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_depth_status")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The walk of v2-s5-m3 from its records.")
    parser.add_argument("--results", type=Path, help="the downloaded results folder of m3's state")
    return parser.parse_args()


def main() -> int:
    """Print the walk."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    manifest = load_fold_manifest(project.fold_manifest_file)
    settings = load_depth_settings(project.depth_followup_config_file, manifest,
                                   project.project_root)  # fmt: skip
    results = args.results or (
        project.project_root / "artifacts" / "v2_cloud" / settings.state / "results"
    )
    status = status_of(settings, results)
    LOGGER.info("finished %s", list(status.finished))
    LOGGER.info("runnable now: %s", list(status.runnable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
