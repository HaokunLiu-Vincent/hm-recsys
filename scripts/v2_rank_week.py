"""CLI for v2-s4-m0: one week's sources, table at depth 800 and pre-ranker samples (a CPU job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s4m0-ranking \
        --milestone v2-s4-m0 --name s4m0-week-v1 --part week-V1 -- \
        python scripts/v2_rank_week.py --part week-V1

The part is week-<V week>, or check-F4: the V path run on F4 and compared with stage 3's table
and samples (any difference stops; nothing is changed to make it pass). A V week needs R12's
chain job first. Steps (hmrec.ranking.week): R12's vectors, R4's source, the lookups, the table
at the locked depth (no label), then the week's labels (the read recorded first) and the
pre-ranker's samples by the lock's sampling; F4 then its check. Each step runs in its own
process; a step whose output exists is skipped, so the same command resumes a run that stopped.
Up to three part jobs run side by side, each writing only its own week's files and tables. The
inputs are copied to the local disk and checked first. Runs once per job (hmrec.job_once).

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
from hmrec.ranking.job import ranking_step_run, require_machine, start_ranking_job  # noqa: E402
from hmrec.ranking.steps import week_of_part, week_steps  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_rank_week")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One week of v2-s4-m0 (V path).")
    parser.add_argument("--part", help="week-<V week> or check-F4 (the job's part)")
    parser.add_argument(
        "--one", nargs=2, metavar=("WEEK", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(week: str, step: str, run_id: str) -> None:
    """One step in this process (the torch side is imported only here)."""
    from hmrec.ranking.week import run_step  # noqa: PLC0415  (torch only here)

    run = ranking_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    run_step(run, week, step)


def run_job(part: str) -> int:
    """Every step of the part's week in its own process; return 1 if a step stopped."""
    week = week_of_part(part)
    run = start_ranking_job(get_paths(), os.environ, part, "")
    require_machine(run, run.settings.machine, "cpu")
    steps = week_steps(run.settings, week)
    LOGGER.info("run %s: %s, steps %s; runtime %s", run.run_id, week, steps,
                run.runtime.columns())  # fmt: skip
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root),
    }
    script = Path(__file__).resolve()
    if not run_steps_in_processes(script, run.run_id, [week], steps, environment):
        return 1
    LOGGER.info("run %s: every step finished; state %s", run.run_id, run.paths.state_root)
    return 0


def main() -> int:
    """Run one step (--one), or every step of the part once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id:
            raise ValueError("--one needs --run-id")
        run_one(args.one[0], args.one[1], args.run_id)
        return 0
    if not args.part:
        raise ValueError("give --part week-<V week> or check-F4")
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name,
                    lambda: run_job(args.part))  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
