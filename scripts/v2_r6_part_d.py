"""CLI for v2-s2-m1: part D when v2's R6 replaces v1's (CPU v2 jobs on the stage-2 state).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m0-recall \
        --milestone v2-s2-m1 --name s2m1-part-d-d1 --part D1 -- \
        python scripts/v2_r6_part_d.py --stage generate --folds D1 --search-state scratch/s2m1-r6
    ... --name s2m1-part-d-evaluate -- \
        python scripts/v2_r6_part_d.py --stage evaluate --search-state scratch/s2m1-r6

Refuses unless the search's chain stage chose v2's R6 (hmrec.r6_search.part_d). generate
(one week per job, --part): the week's model and vectors, v2's R6 at 700 and R7's selected
configuration again, into the stage-2 state under names of their own (v1's R6 files stay).
evaluate (alone on the state): v2-s2-m0's evaluation again with v2's R6 in the base; it
reports per channel whether the selected configuration would still be selected and changes
nothing. Runs once per job (hmrec.job_once).

Exit code 0: the stage's outputs exist.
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
from hmrec.r6_search.job import start_search_run, with_state  # noqa: E402
from hmrec.r6_search.part_d import generate_week, load_part_d, run_evaluation_again  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process  # noqa: E402

LOGGER = get_logger("scripts.v2_r6_part_d")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Part D of the search of R6.")
    parser.add_argument("--stage", required=True, choices=("generate", "evaluate"))
    parser.add_argument("--folds", nargs="+", help="D weeks of stage generate, e.g. D1")
    parser.add_argument("--search-state", required=True, help="the search's state, scratch/<name>")
    return parser.parse_args()


def run_job(args: argparse.Namespace) -> int:
    """Run the stage; return 0.

    Raises:
        ValueError: If the job's state is not the stage-2 state, or a week is missing.
    """
    started = start_search_run(get_paths(), os.environ, f"part-d-{args.stage}", Path(__file__).name)
    if started.paths.state_root != started.stage2.state_root:
        raise ValueError("part D runs on the stage-2 state (settings.stage2_state)")
    part = load_part_d(with_state(started, args.search_state))
    if args.stage == "evaluate":
        for row in run_evaluation_again(part):
            LOGGER.info("%s: still selected %s", row["channel"], row["still_selected"])
        return 0
    if not args.folds:
        raise ValueError("stage generate needs --folds")
    for fold in args.folds:
        generate_week(part, fold)
        LOGGER.info("%s: v2's R6 and R7 again written", fold)
    return 0


def main() -> int:
    """Run the stage once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args)
    )


if __name__ == "__main__":
    sys.exit(main())
