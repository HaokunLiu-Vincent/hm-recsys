"""CLI for v2-s3-m0, on the laptop: the RRF check and the tables from the week jobs' sums.

    bash infra/operate.sh v2-download-records states/s3m0-prerank
    uv run python scripts/v2_prerank_tables.py --stage check   # after D1-D4: the RRF check
    uv run python scripts/v2_prerank_tables.py --stage all     # after F1-F4: every table

Copies the state's tables of the milestone into results/v2_s3_m0/ (an existing copy must be
byte-identical) and writes, each once (hmrec.preranking.tables): rrf_check.csv (the D weeks'
RRF Recall@300 at the lock's four depths against the lock's values), and with --stage all
baselines.csv, v1_union.csv, misses.csv and r5_refit.csv. Reads no label: the sums were made
by the week jobs.

Exit code 0: the RRF check holds at every depth. 1: a depth differs; stop (the F weeks are not
run, docs/proposal.md §5.7).
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.preranking.settings import load_prerank_settings
from hmrec.preranking.tables import run_tables

LOGGER = get_logger("scripts.v2_prerank_tables")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The tables of v2-s3-m0 (laptop).")
    parser.add_argument("--stage", required=True, choices=["check", "all"])
    parser.add_argument("--records", type=Path, help="the downloaded state's results/ folder")
    return parser.parse_args()


def main() -> int:
    """Write the tables of the stage; return 1 if the RRF check differs at a depth."""
    args = parse_args()
    setup_logging(logging.INFO)
    paths = get_paths()
    settings = load_prerank_settings(paths.preranking_config_file)
    default = paths.project_root / "artifacts" / "v2_cloud" / settings.state / "results"
    failed = run_tables(paths, settings, args.records or default, args.stage == "all")
    LOGGER.info("the RRF check: %s", "ok" if not failed else f"depths {failed} differ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
