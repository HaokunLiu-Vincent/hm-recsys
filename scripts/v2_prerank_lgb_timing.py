"""CLI for v2-s3-m0: the unit times of the LightGBM arm (a CPU v2 job; LightGBM side).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s3m0-prerank \
        --milestone v2-s3-m0 --name s3m0-timing-lightgbm --part lightgbm -- \
        python scripts/v2_prerank_lgb_timing.py --arm lightgbm

After D1-D4's samples and F1's table are committed: the plan's default LightGBM arm (binary,
63 leaves, 300 trees, learning rate 0.1, 80 negatives per positive, the base group) trained for
the target F1 on D1-D4's samples and scored on F1's full table; the seconds of reading,
preparing, training and scoring, the rows per second and the true peak go to
timing_lightgbm.csv (hmrec.preranking.lgb_timing). Time only: no recall is computed and no F
label is read; the model is not kept. This process never imports torch. Runs once per job
(hmrec.job_once), from committed code.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.preranking.job import start_prerank_job  # noqa: E402
from hmrec.preranking.lgb_timing import run_lgb_timing  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_prerank_lgb_timing")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The LightGBM arm's unit times (v2-s3-m0).")
    parser.add_argument("--arm", required=True, choices=["lightgbm"], help="the arm")
    return parser.parse_args()


def run_job() -> int:
    """Time the arm; return 0."""
    run = start_prerank_job(get_paths(), os.environ, "timing-lightgbm", Path(__file__).name)
    row = run_lgb_timing(run)
    LOGGER.info("timing: %s", row)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
