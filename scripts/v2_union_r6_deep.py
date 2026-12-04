"""CLI for v2-s2-m3: v2's R6 at 1,000 for D1-D4 (a CPU v2 job on the stage-2 state).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 40 --state states/s2m0-recall \
        --milestone v2-s2-m3 --name s2m3-r6-deep -- \
        python scripts/v2_union_r6_deep.py

Scores v2's R6 vectors of each D week over A(a) to 1,000 by the torch path on the CPU and
writes search/{fold}/r6_twotower.v2_1000.parquet with its record; compares its first 700 rows
with the file at 700 (hmrec.union_search.r6_deep). Reads no label. Runs alone on the state, once
per job (hmrec.job_once). Stops if the process passes the memory line (then the union keeps
R6 at 700; docs/decisions.md says so).

Exit code 0: the four files exist.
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
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402
from hmrec.union_search.job import start_union_run  # noqa: E402
from hmrec.union_search.r6_deep import r6_deep_week  # noqa: E402
from hmrec.union_search.run import check_memory  # noqa: E402

LOGGER = get_logger("scripts.v2_union_r6_deep")


def run_job() -> int:
    """R6 at 1,000 for every D week; return 0.

    Raises:
        ValueError: If the job's state is not the stage-2 state.
    """
    run = start_union_run(get_paths(), os.environ, "r6-deep", Path(__file__).name)
    if run.paths.state_root != run.stage2.state_root:
        raise ValueError("R6 at 1,000 runs on the stage-2 state (settings.stage2_state)")
    for fold in run.settings.folds:
        row = r6_deep_week(run, fold)
        if row is not None:
            LOGGER.info(
                "%s: %s rows, %s queries differ in the first 700",
                fold,
                row["rows"],
                row["queries_differing"],
            )
        check_memory(run, f"{fold} R6 at 1,000")
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
