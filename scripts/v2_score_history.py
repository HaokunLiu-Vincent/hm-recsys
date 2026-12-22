"""CLI for v2-s6-m3, part D: the history of the score sources' signals (a v2 job on the CPU).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s6m3-history \
        --milestone v2-s6-m3 --name s6m3-history -- \
        python scripts/v2_score_history.py

Computes, for the kept weeks D2-T3, the values the new signals of configs/v2/score_sources.yaml
would have had (hmrec.kept_weeks.history): read-only on the kept states, tables in this job's own
state. The labels of F1-V4 are read for the strengths, each read recorded first; no label of a T
week is read. Four steps, each in its own process (torch and LightGBM may not share one). Runs once
per job (hmrec.job_once), from committed code; a job that stopped is resumed with the same command.

Exit code 0: every table is written.
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.kept_weeks.history import GAINS, LOSSES, STEPS, VECTORS  # noqa: E402
from hmrec.kept_weeks.history_context import (  # noqa: E402
    ITEM,
    history_step_run,
    start_history_job,
)
from hmrec.kept_weeks.records import finish_part, run_step  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_score_history")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The history of the score sources' signals.")
    parser.add_argument("--one", nargs=2, metavar=("ITEM", "STEP"),
                        help="run ONE step in this process")  # fmt: skip
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(step: str, run_id: str) -> None:
    """One step in this process; the step's side is imported only here."""
    run = history_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    if step == LOSSES:
        from hmrec.kept_weeks.history_torch import run_losses as work  # noqa: PLC0415
    elif step == GAINS:
        from hmrec.kept_weeks.history_lgb import run_gains as work  # noqa: PLC0415
    elif step == VECTORS:
        from hmrec.kept_weeks.history import run_vectors as work  # noqa: PLC0415
    else:
        from hmrec.kept_weeks.history import run_tables as work  # noqa: PLC0415
    run_step(run.own, ITEM, step, partial(work, run))


def run_job() -> int:
    """Every step in its own process, then the part's row; 1 if a step stopped."""
    run = start_history_job(get_paths(), os.environ, Path(__file__).name)
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {**without_job_key(os.environ),
                   PIPELINE_INPUTS_ROOT_VARIABLE: str(run.own.paths.inputs_root)}  # fmt: skip
    script = Path(__file__).resolve()
    if not run_steps_in_processes(script, run.own.run_id, [ITEM], STEPS, environment):
        return 1
    finish_part(run.own, ITEM)
    return 0


def main() -> int:
    """Run one step (--one), or the job once (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id or args.one[0] != ITEM or args.one[1] not in STEPS:
            raise ValueError(f"--one needs {ITEM!r}, one of {STEPS} and --run-id")
        run_one(args.one[1], args.run_id)
        return 0
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name, run_job)


if __name__ == "__main__":
    sys.exit(main())
