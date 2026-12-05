"""CLI for v2-s2-m3: the frozen candidates of one week, part C (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m3-candidates \
        --milestone v2-s2-m3 --name s2m3-week-f1 --part F1 -- \
        python scripts/v2_frozen_week.py --folds F1

A generated week (F1-F4, V1-V4), after R6's chain is committed: its query list (who buys; the
label sets are dropped and the read is recorded first), R6's vectors from the chain model that
predicts it, R5's factors, then every channel of the lock at its locked quota from the history
before the week's anchor, one part per chunk of queries. A copied week (D1-D4): its query list
and every channel of the lock cut from part A's second run at the locked quota
(hmrec.frozen_candidates.week). Each step runs in its own process. Up to three week jobs run
side by side (--part): each writes only its own week's files and tables. A step whose record
exists is skipped, so the same command resumes a run that stopped (a new job). The inputs are
copied to the local disk and checked first. Runs once per job (hmrec.job_once), from
committed code.

Exit code 0: every step finished. 1: a step stopped (see its log).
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

from hmrec.frozen_candidates.job import frozen_step_run, start_frozen_job  # noqa: E402
from hmrec.frozen_candidates.steps import week_steps  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_frozen_week")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The frozen candidates of part C's weeks.")
    parser.add_argument(
        "--folds", nargs="+", help="D, F or V weeks (default: every week, the D weeks first)"
    )
    parser.add_argument("--steps", nargs="+", help="steps (default: every step of a week)")
    parser.add_argument(
        "--one", nargs=2, metavar=("FOLD", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(fold: str, step: str, run_id: str) -> None:
    """One step in this process (the torch side is imported only here)."""
    from hmrec.frozen_candidates.week import run_week_step  # noqa: PLC0415  (torch only here)

    run = frozen_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    run_week_step(run, fold, step)


def run_job(args: argparse.Namespace) -> int:
    """Every step of the weeks in its own process; return 1 if a step stopped."""
    folds = args.folds or None
    run = start_frozen_job(get_paths(), os.environ, f"week-{'-'.join(folds or ['all'])}", "")
    weeks = folds or [*run.settings.d_weeks, *run.settings.weeks]
    LOGGER.info("run %s: %s; runtime %s", run.run_id, weeks, run.runtime.columns())
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root),
    }
    script = Path(__file__).resolve()
    for week in weeks:
        # A copied D week has its own steps (the query list and the lock's channels).
        steps = args.steps or week_steps(run.lock, copied=week in run.settings.d_weeks)
        LOGGER.info("%s: steps %s", week, steps)
        if not run_steps_in_processes(script, run.run_id, [week], steps, environment):
            return 1
    LOGGER.info("run %s: every step finished; state %s", run.run_id, run.paths.state_root)
    return 0


def main() -> int:
    """Run one step (--one), or every step once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id:
            raise ValueError("--one needs --run-id")
        run_one(args.one[0], args.one[1], args.run_id)
        return 0
    process = load_v2_process(get_paths(), os.environ)
    return run_once(
        process.paths.job_records_dir, os.environ, Path(__file__).name, lambda: run_job(args)
    )


if __name__ == "__main__":
    sys.exit(main())
