"""CLI for v2-s2-m1: build the base training arrays of the search of R6 (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 \
        --milestone v2-s2-m1 --name s2m1-arrays -- python scripts/v2_r6_arrays.py

Builds, once, every set of arrays (window, history length) the trainings of part B need
that does not exist yet: v1's (w182_h20), compared file by file with v1's arrays
(configs/v2/r6_v1_arrays_manifest.json), and those of history_50 and window_365. After
round 1, the same command builds the combination's set if it needs a new one
(hmrec.r6_search.arrays). Reads no label. Runs once per job (hmrec.job_once).

Exit code 0: every set exists.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import logging  # noqa: E402  (after the thread setup above, see comment)
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.r6_search.arrays import run_arrays  # noqa: E402
from hmrec.r6_search.job import start_search_run  # noqa: E402
from hmrec.r6_search.settings import array_key, option_config  # noqa: E402
from hmrec.r6_search.stages import all_trainings  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_r6_arrays")


def run_job() -> int:
    """Every missing set of arrays; return 0."""
    run = start_search_run(get_paths(), os.environ, "arrays", Path(__file__).name)
    configs = {}
    for option in all_trainings(run):
        config = option_config(run.lock_config, option, run.device)
        configs.setdefault(array_key(config), config)
    for key, config in sorted(configs.items()):
        run_arrays(run, config)
        LOGGER.info("arrays %s: complete", key)
    return 0


def main() -> int:
    """Build the arrays once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
