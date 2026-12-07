"""CLI for v2-s4-m0: the unit time of the LightGBM ranker (a CPU v2 job, LightGBM side).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-timing --part timing -- \
        python scripts/v2_rank_timing.py --part timing

After the labels job: v1's locked hyperparameters on f0, trained for V1 on the samples of F1-F4
at 40 negatives per positive to 1,000 trees (the seconds after every 100), then V1's wide table
scored; time and memory only, nothing kept and no label read (hmrec.ranking.timing). Runs once
per job (hmrec.job_once), from committed code.

Exit code 0: the timing tables are written.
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
from hmrec.ranking.job import start_ranking_job  # noqa: E402
from hmrec.ranking.timing import run_timing  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_timing")
PART = "timing"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The unit time of the LightGBM ranker.")
    parser.add_argument("--part", required=True, choices=[PART], help="the job's part")
    return parser.parse_args()


def run_job() -> int:
    """The unit time; return 0."""
    run = start_ranking_job(get_paths(), os.environ, PART, Path(__file__).name)
    LOGGER.info("run %s: the unit time; runtime %s", run.run_id, run.runtime.columns())
    run_timing(run)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
