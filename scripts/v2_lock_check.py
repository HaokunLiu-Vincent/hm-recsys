"""CLI for v2-s2-m3, part B: the lock's check and the channels outside it on D1-D4 (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state scratch/s2m3-ceiling \
        --milestone v2-s2-m3 --name s2m3-lock-check -- \
        python scripts/v2_lock_check.py

After configs/v2/recall.lock.yaml is committed. On part A's second run's state: the lock
applied to the D weeks' files must give the lock's table at every depth, measure and week
(lock_check.csv), and the table of the channels outside the lock (outside_lock.csv, which
selects nothing) is written next to it (hmrec.union_search.lock_check). Reads the label sets of
D1-D4 only, each read recorded first. Runs once per job (hmrec.job_once), from committed code.

Exit code 0: every row of lock_check.csv is ok. 1: a row differs (both tables are written
first); part C does not start.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import logging  # noqa: E402  (after the thread setup above, see comment)
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.frozen_candidates.lock import load_recall_lock  # noqa: E402
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402
from hmrec.union_search.ceiling_context import start_ceiling_job  # noqa: E402
from hmrec.union_search.lock_check import load_lock_check_settings, run_lock_check  # noqa: E402

LOGGER = get_logger("scripts.v2_lock_check")


def run_job() -> int:
    """The check; return 0 if every row is ok, else 1."""
    run = start_ceiling_job(get_paths(), os.environ, "lock-check", Path(__file__).name)
    lock = load_recall_lock(run.paths.recall_lock_file)
    settings = load_lock_check_settings(run.paths.lock_check_config_file)
    passed = run_lock_check(run, lock, settings)
    LOGGER.info("the lock's check: %s", "every row is ok" if passed else "a row differs")
    return 0 if passed else 1


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
