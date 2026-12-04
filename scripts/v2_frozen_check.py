"""CLI for v2-s2-m3: the check of the frozen candidates of part C (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m3-candidates \
        --milestone v2-s2-m3 --name s2m3-check -- \
        python scripts/v2_frozen_check.py

After the chain and week jobs: every output of every week against its record, each channel's
lists against the week's query list and its quota, the union's candidates per query, and the
chains' records against one another and against the weeks' vectors
(hmrec.frozen_candidates.check). Writes frozen_check.csv and chain_check.csv once. Reads no
label and changes no output. Runs alone on the state, once per job (hmrec.job_once).

Exit code 0: every row is ok. 1: a row differs (both tables are written first).
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import logging  # noqa: E402  (after the thread setup above, see comment)
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.frozen_candidates.check import run_check  # noqa: E402
from hmrec.frozen_candidates.job import start_frozen_job  # noqa: E402
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_frozen_check")


def run_job() -> int:
    """Run the check; return 0 if every row is ok, else 1."""
    run = start_frozen_job(get_paths(), os.environ, "check", Path(__file__).name)
    passed = run_check(run)
    LOGGER.info("the check of part C: %s", "every row is ok" if passed else "a row differs")
    return 0 if passed else 1


def main() -> int:
    """Run the check once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
