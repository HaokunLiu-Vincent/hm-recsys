"""CLI for v2-s2-m3: the tables of part A's second run, at a uniform ceiling (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state scratch/s2m3-ceiling \
        --milestone v2-s2-m3 --name s2m3-ceiling-tables -- \
        python scripts/v2_ceiling_tables.py

After the four week jobs (scripts/v2_ceiling_week.py). Table 1 from the weeks' sums; the
curve, the budgets, leave one out, the inclusion, the proposed unions, add one in and Table 2
from the weeks' material; then the D weeks' label sets again (each read recorded first) for the
reference and the RRF Recall@300 of the unions it is reported for
(hmrec.union_search.ceiling_run). Writes the tables into {state}/results/. Runs alone on the
state, once per job (hmrec.job_once), from committed code.

Exit code 0: every table was written.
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
from hmrec.logging_utils import setup_logging  # noqa: E402
from hmrec.paths import get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402
from hmrec.union_search.ceiling_context import start_ceiling_job  # noqa: E402
from hmrec.union_search.ceiling_run import run_ceiling_tables  # noqa: E402


def run_job() -> int:
    """The tables; return 0."""
    run_ceiling_tables(
        start_ceiling_job(get_paths(), os.environ, "ceiling-tables", Path(__file__).name)
    )
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
