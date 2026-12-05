"""CLI for v2-s3-m0: one week's sources, table or samples, and measures (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s3m0-prerank \
        --milestone v2-s3-m0 --name s3m0-week-d1 --part D1 -- \
        python scripts/v2_prerank_week.py --weeks D1

A D week: R5 fitted again and compared with its frozen R5 candidates, R4's source, the
lookups, then its labels (the read recorded first): the RRF and R6 sums at the lock's four
depths, the misses, and the training samples with every column. An F week (after R12's chain
job): R12's vectors, R4's source, the lookups, the full table (no label), then its labels: the
untrained baselines' sums and, for F1-F3, the samples (hmrec.preranking.week). Each step runs in
its own process; a step whose output exists is skipped, so the same command resumes a run that
stopped (a new job). Up to three week jobs run side by side (--part): each writes only its own
week's files and tables. The inputs are copied to the local disk and checked first. Runs once
per job (hmrec.job_once), from committed code.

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

from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.preranking.job import prerank_step_run, start_prerank_job  # noqa: E402
from hmrec.preranking.steps import week_steps  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_prerank_week")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One week of v2-s3-m0.")
    parser.add_argument("--weeks", nargs="+", help="D or F weeks (default: every week)")
    parser.add_argument("--steps", nargs="+", help="steps (default: every step of a week)")
    parser.add_argument(
        "--one", nargs=2, metavar=("WEEK", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(week: str, step: str, run_id: str) -> None:
    """One step in this process (the torch side is imported only here)."""
    from hmrec.preranking.week import run_step  # noqa: PLC0415  (torch only here)

    run = prerank_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    run_step(run, week, step)


def run_job(args: argparse.Namespace) -> int:
    """Every step of the weeks in its own process; return 1 if a step stopped."""
    weeks = args.weeks or None
    run = start_prerank_job(get_paths(), os.environ, f"week-{'-'.join(weeks or ['all'])}", "")
    names = weeks or list(run.settings.weeks)
    LOGGER.info("run %s: %s; runtime %s", run.run_id, names, run.runtime.columns())
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root),
    }
    script = Path(__file__).resolve()
    for week in names:
        steps = args.steps or week_steps(run.settings, week)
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
