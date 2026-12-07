"""CLI for v2-s4-m0: the ranker's samples and the untrained baselines (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-labels --part labels -- \
        python scripts/v2_rank_labels.py --part labels

After the eight wide tables: each panel week's labels read once (recorded first), its samples
aligned with its wide parts, and for V1-V4 the MAP@12 of the pre-ranker's order, the RRF order
and the upper bound, with the two slices (hmrec.ranking.labels_job). A committed week is not
read again. Runs once per job (hmrec.job_once), from committed code.

Exit code 0: every week's samples are committed and the tables are written.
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
from hmrec.ranking.labels_job import LABELS_PART, run_labels  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_labels")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The ranker's samples and the baselines.")
    parser.add_argument("--part", required=True, choices=[LABELS_PART], help="the job's part")
    return parser.parse_args()


def run_job() -> int:
    """The samples and the baselines; return 0."""
    run = start_ranking_job(get_paths(), os.environ, LABELS_PART, Path(__file__).name)
    LOGGER.info("run %s: samples and baselines; runtime %s", run.run_id, run.runtime.columns())
    run_labels(run)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
