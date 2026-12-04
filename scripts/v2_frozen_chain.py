"""CLI for v2-s2-m3: one chain of part C, R6 or R12, continued over D4-V3 (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state states/s2m3-candidates \
        --milestone v2-s2-m3 --name s2m3-chain-r6 --part r6 -- \
        python scripts/v2_frozen_chain.py --chain r6

From the lock's model that predicts D4 (configs/v2/recall.lock.yaml, checked by its sha256),
the selected weekly update on D4, F1-F4 and V1-V3 in order; each week's model is committed
with its record and each read of a week's purchases is recorded first
(hmrec.frozen_candidates.chains). The two chains run side by side as part jobs: each writes
only its own folders and tables. A new job with the same command continues from the last
committed week. Runs once per job (hmrec.job_once), from committed code.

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

from hmrec.frozen_candidates.chains import continue_chain  # noqa: E402
from hmrec.frozen_candidates.job import start_frozen_job  # noqa: E402
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One chain of part C (R6 or R12).")
    parser.add_argument("--chain", required=True, choices=["r6", "r12"], help="the chain")
    return parser.parse_args()


def run_job(chain: str) -> int:
    """Continue the chain; return 0."""
    run = start_frozen_job(get_paths(), os.environ, f"chain-{chain}", Path(__file__).name)
    continue_chain(run, chain)
    return 0


def main() -> int:
    """Run the chain once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.chain)
    )


if __name__ == "__main__":
    sys.exit(main())
