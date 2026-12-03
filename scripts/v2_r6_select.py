"""CLI for v2-s2-m1: one stage of the selection of the search of R6 (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 20 --state scratch/s2m1-r6 \
        --milestone v2-s2-m1 --name s2m1-select-qualify -- \
        python scripts/v2_r6_select.py --stage qualify

Stages, in order (hmrec.r6_search.stages): qualify (part B, round 1), base (part B),
update (part C), chain (part D). Each reads the measure rows of the weeks (no label) and
writes its tables once into {state}/results/. Runs alone on the state, once per job
(hmrec.job_once).

Exit code 0: the stage's tables were written.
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
from hmrec.r6_search.stages import run_base, run_chain, run_qualify, run_update  # noqa: E402
from hmrec.r6_search.train import epochs_of  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_r6_select")
STAGES = ("qualify", "base", "update", "chain")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One stage of the selection of R6.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    return parser.parse_args()


def run_job(stage: str) -> int:
    """Run the stage; return 0."""
    run = start_search_run(get_paths(), os.environ, f"select-{stage}", Path(__file__).name)
    epochs = epochs_of(run.lock_config)
    if stage == "qualify":
        run_qualify(run, epochs)
    elif stage == "base":
        LOGGER.info("the base of v2: %s", run_base(run, epochs))
    elif stage == "update":
        LOGGER.info("the update: %s", run_update(run))
    else:
        LOGGER.info("v2's R6 replaces v1's: %s", run_chain(run))
    return 0


def main() -> int:
    """Run the stage once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args.stage)
    )


if __name__ == "__main__":
    sys.exit(main())
