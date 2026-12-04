"""CLI for v2-s2-m2: the speed of R12's default on the job's device (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 60 --state scratch/s2m2-r12 \
        --milestone v2-s2-m2 --name s2m2-timing-cpu --part cpu -- \
        python scripts/v2_r12_timing.py --key cpu

Trains the default (sasrec_id, history 20, seed 42) for one epoch on the job's device and
records its time per step in r12_timing_{key}.csv (hmrec.r12_search.timing). It measures
speed only: no model or vectors are saved and nothing is selected (the user's answer to
phase 1, 2026-12-04). Reads no label. Writes only its own table (--part). Runs once per job
(hmrec.job_once).

Exit code 0: the epoch is recorded.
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
from hmrec.r12_search.job import start_r12_run  # noqa: E402
from hmrec.r12_search.timing import run_timing  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

TIMED_EPOCHS = 1


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The speed of R12's default on this device.")
    parser.add_argument("--key", required=True, help="the table's key, e.g. cpu")
    return parser.parse_args()


def run_job(key: str) -> int:
    """Time the epoch; return 0."""
    run = start_r12_run(get_paths(), os.environ, f"timing-{key}", Path(__file__).name)
    run_timing(run, key, TIMED_EPOCHS)
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.key)
    )


if __name__ == "__main__":
    sys.exit(main())
