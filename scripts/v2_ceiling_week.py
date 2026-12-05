"""CLI for v2-s2-m3: one D week of part A's second run, at a uniform ceiling (a CPU v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state scratch/s2m3-ceiling \
        --milestone v2-s2-m3 --name s2m3-ceiling-d1 --part D1 -- \
        python scripts/v2_ceiling_week.py --folds D1

The twelve channels of the week at the ceiling (configs/v2/union_ceiling.yaml), one part per
chunk of queries (hmrec.union_search.ceiling_generate), then the measure step: the week's label
sets (the read recorded first), Table 1's sums and the union's material
(hmrec.union_search.ceiling_measure). Each step runs in its own process. Up to three week jobs
run side by side (--part): each writes only its own week's files and tables. A step whose
record exists is skipped, so the same command resumes a run that stopped (a new job). The
inputs are copied to the local disk and checked first. Runs once per job (hmrec.job_once),
from committed code.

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
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402
from hmrec.union_search.ceiling_context import ceiling_step_run, start_ceiling_job  # noqa: E402
from hmrec.union_search.ceiling_settings import MEASURE_STEP, week_steps  # noqa: E402

LOGGER = get_logger("scripts.v2_ceiling_week")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One D week of part A at the ceiling.")
    parser.add_argument("--folds", nargs="+", help="D weeks (default: every week)")
    parser.add_argument("--steps", nargs="+", help="steps (default: every step of a week)")
    parser.add_argument(
        "--one", nargs=2, metavar=("FOLD", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(fold: str, step: str, run_id: str) -> None:
    """One step in this process (the torch side is imported only for a channel step)."""
    run = ceiling_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    if step == MEASURE_STEP:
        from hmrec.union_search.ceiling_measure import measure_week  # noqa: PLC0415

        measure_week(run, fold)
        return
    from hmrec.union_search.ceiling_generate import generate_step  # noqa: PLC0415  (torch)

    generate_step(run, fold, step)


def run_job(args: argparse.Namespace) -> int:
    """Every step of the weeks in its own process; return 1 if a step stopped."""
    folds = args.folds or None
    run = start_ceiling_job(get_paths(), os.environ, f"ceiling-{'-'.join(folds or ['all'])}", "")
    weeks = folds or list(run.ceiling.folds)
    steps = args.steps or week_steps(run.ceiling)
    LOGGER.info("run %s: %s, steps %s; runtime %s", run.run_id, weeks, steps, run.runtime.columns())
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root),
    }
    script = Path(__file__).resolve()
    if not run_steps_in_processes(script, run.run_id, weeks, steps, environment):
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
