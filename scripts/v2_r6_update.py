"""CLI for v2-s2-m1: one weekly-update chain of part C (a GPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine n1-standard-8 \
        --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 \
        --milestone v2-s2-m1 --name s2m1-update-lr1e-4-e2 --part lr1e-4_e2 -- \
        python scripts/v2_r6_update.py --option lr1e-4_e2

From the base of v2 (r6_base_selection.csv), fine-tunes on the weeks of D1, D2 and D3 with
the option's settings and writes the vectors predicting D2, D3 and D4
(hmrec.r6_search.update). Each fine-tune's read of a D week's purchases is recorded first.
Each option's job writes only its own folders and tables (--part). Runs once per job
(hmrec.job_once).

Exit code 0: the chain and its vectors exist.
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
from hmrec.r6_search.job import start_search_run  # noqa: E402
from hmrec.r6_search.settings import find_update  # noqa: E402
from hmrec.r6_search.update import run_update_chain  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One weekly-update chain of R6.")
    parser.add_argument("--option", required=True, help="an update option of part C")
    return parser.parse_args()


def run_job(option_name: str) -> int:
    """Run the chain; return 0."""
    run = start_search_run(get_paths(), os.environ, f"update-{option_name}", Path(__file__).name)
    run_update_chain(run, find_update(run.settings, option_name))
    return 0


def main() -> int:
    """Run the chain once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.option)
    )


if __name__ == "__main__":
    sys.exit(main())
