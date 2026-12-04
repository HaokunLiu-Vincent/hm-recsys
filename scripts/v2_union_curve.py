"""CLI for v2-s2-m3: part A, the union of the twelve channels on D1-D4 (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 180 --state scratch/s2m3-union \
        --milestone v2-s2-m3 --name s2m3-union-curve -- \
        python scripts/v2_union_curve.py

Reads the D weeks' label sets (each read recorded first) and the twelve channels' files of the
stage-2 state (checked by their records), and writes the curve, the four budgets, leave one
out, the proposed unions, add one in, the overlap and the reference into {state}/results/
(hmrec.union_search.run). Runs alone on the state, once per job (hmrec.job_once).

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
from hmrec.union_search.job import start_union_run  # noqa: E402
from hmrec.union_search.run import run_curve  # noqa: E402


def run_job() -> int:
    """Part A; return 0."""
    run_curve(start_union_run(get_paths(), os.environ, "union-curve", Path(__file__).name))
    return 0


def main() -> int:
    """Run once per job (hmrec.job_once)."""
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
