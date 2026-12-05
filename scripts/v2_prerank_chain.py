"""CLI for v2-s3-m0: R12's kept chain continued over D4, F1, F2 and F3 (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state states/s3m0-prerank \
        --milestone v2-s3-m0 --name s3m0-chain-r12 --part r12 -- \
        python scripts/v2_prerank_chain.py --chain r12

From the model of the lock's not_candidates that predicts D4 (configs/v2/recall.lock.yaml,
checked by its sha256), R12's selected update on D4, F1, F2 and F3 in order, on the T4; each
week's model is committed to stage 3's state with its record, and each read of a week's
purchases is recorded first (part C's code, hmrec.frozen_candidates.chains, through
hmrec.preranking.sources.continue_r12_chain). A part job: it writes only chains/r12/ and its
tables, so the D weeks' jobs may run beside it. A new job with the same command continues from
the last committed week. Runs once per job (hmrec.job_once), from committed code.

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
from hmrec.logging_utils import setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.preranking.job import start_prerank_job  # noqa: E402
from hmrec.preranking.sources import continue_r12_chain  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="R12's kept chain over D4-F3 (v2-s3-m0).")
    parser.add_argument("--chain", required=True, choices=["r12"], help="the chain (R12 only)")
    return parser.parse_args()


def run_job() -> int:
    """Continue the chain; return 0."""
    run = start_prerank_job(get_paths(), os.environ, "chain-r12", Path(__file__).name)
    continue_r12_chain(run)
    return 0


def main() -> int:
    """Run the chain once per job (hmrec.job_once)."""
    parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
