"""CLI for v2-s5-m3 on the laptop: the cost of depth from the downloaded records.

    bash infra/operate.sh v2-download-records states/s4m0-ranking
    bash infra/operate.sh v2-download-records states/s5m0-test
    bash infra/operate.sh v2-download-records states/s5m3-depth
    uv run python scripts/v2_depth_costs.py

Writes results/v2_s5_m3/depth_costs.csv once (hmrec.depth_followup.costs): the seconds and the
computed USD of the table, the pre-ranker's training and its panel step, a week at 800 and at
1,500. Reads no label.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.data.folds import load_fold_manifest
from hmrec.depth_followup.costs import COST_COLUMNS, cost_rows
from hmrec.depth_followup.settings import load_depth_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.records import write_once

LOGGER = get_logger("scripts.v2_depth_costs")
RECORDS = "v2_s5_m3"
TABLE = "depth_costs.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The cost of depth of v2-s5-m3.")
    parser.add_argument(
        "--states", type=Path, help="the folder of the downloaded states (artifacts/v2_cloud)"
    )
    return parser.parse_args()


def main() -> int:
    """Compute the rows and write the table once."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    manifest = load_fold_manifest(project.fold_manifest_file)
    settings = load_depth_settings(project.depth_followup_config_file, manifest,
                                   project.project_root)  # fmt: skip
    price = load_v2_cloud_config(project.v2_cloud_config_file).prices[settings.machine]
    if price.usd_per_hour is None:
        raise ValueError(f"configs/v2/cloud.yaml has no price of {settings.machine}")
    root = args.states or project.project_root / "artifacts" / "v2_cloud"
    rows = cost_rows(settings, project, root, (settings.machine, price.usd_per_hour))
    path = project.v2_records_dir(RECORDS) / TABLE
    write_once(path, COST_COLUMNS, rows)
    LOGGER.info("%d rows; %s", len(rows), path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
