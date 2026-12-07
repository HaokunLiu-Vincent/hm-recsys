"""CLI for v2-s4-m0: R12's chain continued over F4, V1, V2 and V3 (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-chain-r12 --part chain-r12 -- \
        python scripts/v2_rank_chain.py --part chain-r12

From stage 3's model that predicts F4 (states/s3m0-prerank, chains/r12/F3/, checked by its
record), R12's locked update on F4, V1, V2 and V3 in order, on the T4; each week's model is
committed to stage 4's state with its record, and each read of a week's purchases is recorded
first (hmrec.ranking.chain). A new job with the same command continues from the last committed
week. Runs once per job (hmrec.job_once), from committed code.

Exit code 0: every week of the chain is committed.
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
from hmrec.ranking.chain import continue_chain  # noqa: E402
from hmrec.ranking.job import require_machine, start_ranking_job  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_chain")
PART = "chain-r12"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="R12's chain over F4-V3 (v2-s4-m0).")
    parser.add_argument("--part", required=True, choices=[PART], help="the job's part")
    return parser.parse_args()


def run_job() -> int:
    """Continue the chain; return 0."""
    run = start_ranking_job(get_paths(), os.environ, PART, Path(__file__).name)
    require_machine(run, run.settings.gpu_machine, "cuda")
    LOGGER.info("run %s: R12's chain; runtime %s", run.run_id, run.runtime.columns())
    continue_chain(run)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
