"""CLI for v2-s5-m2's verdict, run in m3 on the laptop when the user has the four scores.

    uv run python scripts/v2_kaggle_verdict.py --blend-public 0.0 --blend-private 0.0 \
        --lightgbm-public 0.0 --lightgbm-private 0.0

Reads the Public and Private scores of the two files, and writes the two readings and the two
predictions' "inside", "below" or "above" by configs/v2/kaggle.yaml (verdict), not by judgement,
into results/v2_s5_m2/kaggle_verdict.csv (written once). The Private score counts; the Public
score is recorded only. Nothing is reselected, retuned, relocked or resubmitted after it.
"""

import argparse
import logging
import sys
from pathlib import Path

from hmrec.kaggle.settings import load_kaggle_settings
from hmrec.kaggle.verdict import VERDICT_COLUMNS, Scores, verdict_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.records import write_once

LOGGER = get_logger("scripts.v2_kaggle_verdict")
VERDICT_TABLE = Path("results") / "v2_s5_m2" / "kaggle_verdict.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The reading of the two Kaggle scores.")
    for name in ("blend-public", "blend-private", "lightgbm-public", "lightgbm-private"):
        parser.add_argument(f"--{name}", type=float, required=True, help=f"the {name} score")
    parser.add_argument("--out", type=Path, help="the table (default results/v2_s5_m2/...)")
    return parser.parse_args()


def main() -> int:
    """Write the verdict's table."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_kaggle_settings(project.kaggle_config_file, project.project_root)
    scores = Scores(
        args.blend_public, args.blend_private, args.lightgbm_public, args.lightgbm_private
    )
    rows = verdict_rows(scores, settings.verdict)
    target = args.out or project.project_root / VERDICT_TABLE
    write_once(target, VERDICT_COLUMNS, rows)
    for row in rows:
        LOGGER.info(
            "%s: d %s, %s; prediction %s", row["pair"], row["d"], row["reading"], row["prediction"]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
