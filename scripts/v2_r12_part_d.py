"""CLI for v2-s2-m2: part D, the kept files of R12's selected chain (CPU v2 jobs).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m0-recall \
        --milestone v2-s2-m2 --name s2m2-part-d-d1 --part D1 -- \
        python scripts/v2_r12_part_d.py --folds D1 --search-state scratch/s2m2-r12

Runs on the stage-2 state and reads the search's state: per week the model that predicts it,
its vectors and R12 at 400, into the stage-2 state under names of their own
(hmrec.r12_search.part_d). Reads no label. One week per job (--part). Runs once per job
(hmrec.job_once).

Exit code 0: the week's files exist.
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
from hmrec.r12_search.context import with_state  # noqa: E402
from hmrec.r12_search.job import start_r12_run  # noqa: E402
from hmrec.r12_search.part_d import keep_week  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_r12_part_d")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Part D of the search of R12.")
    parser.add_argument("--folds", nargs="+", required=True, help="D weeks, e.g. D1")
    parser.add_argument("--search-state", required=True, help="the search's state, scratch/<name>")
    return parser.parse_args()


def run_job(args: argparse.Namespace) -> int:
    """Keep the weeks' files; return 0.

    Raises:
        ValueError: If the job's state is not the stage-2 state.
    """
    started = start_r12_run(get_paths(), os.environ, "part-d", Path(__file__).name)
    if started.paths.state_root != started.stage2.state_root:
        raise ValueError("part D runs on the stage-2 state (settings.stage2_state)")
    search = with_state(started, args.search_state)
    for fold in args.folds:
        keep_week(search, started.stage2, fold)
        LOGGER.info("%s: R12's model, vectors and file kept", fold)
    return 0


def main() -> int:
    """Run part D once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args)
    )


if __name__ == "__main__":
    sys.exit(main())
