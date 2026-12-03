"""CLI for v2-s2-m1: measure one D week of the search of R6 (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 \
        --milestone v2-s2-m1 --name s2m1-measure-d1 --part D1 -- \
        python scripts/v2_r6_measure.py --folds D1

Reads the week's label sets (D weeks only; each read recorded first), scores every model's
vectors of the week that has no row yet with the torch path on the CPU, and appends one row
of the week's sums per model to r6_measures_{fold}.csv (hmrec.r6_search.measure). Up to
three weeks side by side (--part): each writes only its own week's tables. Runs once per job
(hmrec.job_once).

Exit code 0: every complete model of the week is measured.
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
from hmrec.r6_search.job import start_search_run  # noqa: E402
from hmrec.r6_search.measure import run_week  # noqa: E402
from hmrec.r6_search.train import epochs_of  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_r6_measure")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Measure D weeks of the search of R6.")
    parser.add_argument("--folds", nargs="+", required=True, help="D weeks, e.g. D1")
    return parser.parse_args()


def run_job(folds: list[str]) -> int:
    """Measure the weeks; return 0."""
    run = start_search_run(
        get_paths(), os.environ, f"measure-{'-'.join(folds)}", Path(__file__).name
    )
    for fold in folds:
        added = run_week(run, fold, epochs_of(run.lock_config))
        LOGGER.info("%s: %d rows added", fold, added)
    return 0


def main() -> int:
    """Measure once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.folds)
    )


if __name__ == "__main__":
    sys.exit(main())
