"""CLI for v2-s6-m3, part C3: R12's weekly update made again, measured on V4 (v2 jobs).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <the part's machine> \
        --threads all --timeout-minutes <limit> --state states/s6m3-r12 --part <part> \
        --milestone v2-s6-m3 --name s6m3-<part> -- \
        python scripts/v2_r12_repeats.py --run <part>

A job runs one part of configs/v2/r12_repeats.yaml, and only a part whose `after` parts have
finished (hmrec.kept_weeks.repeats_job). A GPU part (device cuda) runs from the GPU image. Each step
runs in a process of its own (torch and LightGBM may not share one, and every update starts fresh).
Runs once per job (hmrec.job_once), from committed code; a job that stopped is resumed with the same
command. V4's label sets are read by the parts control-check and evaluate, each read recorded first;
no label of a T week is read.

Exit code 0: the part's tables are written (control-check: and the control gave V4's record).
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above, see comment)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.kept_weeks.records import finish_part, run_step  # noqa: E402
from hmrec.kept_weeks.repeats_context import (  # noqa: E402
    RepeatRun,
    repeats_step_run,
    start_repeats_job,
)
from hmrec.kept_weeks.repeats_job import (  # noqa: E402
    CHECK,
    EVALUATE,
    INPUTS,
    LIGHTGBM_STEPS,
    TENSORS,
    UPDATE,
    part_steps,
    start_part,
)
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_r12_repeats")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="R12's weekly update made again (V4).")
    parser.add_argument("--run", metavar="PART", help="the part this job runs")
    parser.add_argument("--one", nargs=2, metavar=("ITEM", "STEP"),
                        help="run ONE step in this process")  # fmt: skip
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def work_of(run: RepeatRun, item: str, step: str) -> Callable[[], None]:
    """The step's work; the step's side is imported only here."""
    if step == INPUTS:
        from hmrec.kept_weeks.repeats_inputs import run_inputs as work  # noqa: PLC0415
    elif step == UPDATE:
        from hmrec.kept_weeks.repeats_chain import run_update as work  # noqa: PLC0415
    elif step == TENSORS:
        from hmrec.kept_weeks.repeats_chain import run_tensors as work  # noqa: PLC0415
    elif step == CHECK:
        from hmrec.kept_weeks.repeats_compare import run_control_check as work  # noqa: PLC0415
    elif step == EVALUATE:
        from hmrec.kept_weeks.repeats_evaluate import run_evaluate as work  # noqa: PLC0415
    elif step in LIGHTGBM_STEPS:
        from hmrec.kept_weeks.repeats_lgb import run_lgb_step  # noqa: PLC0415

        return lambda: run_lgb_step(run, item, step)
    else:
        from hmrec.kept_weeks.repeats_torch import run_torch_step  # noqa: PLC0415

        return lambda: run_torch_step(run, item, step)
    return lambda: work(run, item)


def run_one(item: str, step: str, run_id: str) -> None:
    """One step in this process, then its row."""
    run = repeats_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    run_step(run.own, item, step, work_of(run, item, step))


def run_part(name: str) -> int:
    """Every step of the part in its own process, then the part's row; 1 if a step stopped."""
    run = start_repeats_job(get_paths(), os.environ, name, Path(__file__).name)
    part = start_part(run, name)
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {**without_job_key(os.environ),
                   PIPELINE_INPUTS_ROOT_VARIABLE: str(run.own.paths.inputs_root)}  # fmt: skip
    script = Path(__file__).resolve()
    for item, step in part_steps(run, part):
        if not run_steps_in_processes(script, run.own.run_id, [item], [step], environment):
            return 1
    finish_part(run.own, name)
    return 0


def main() -> int:
    """Run one step (--one), or one part once (--run; hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id:
            raise ValueError("--one needs --run-id")
        run_one(args.one[0], args.one[1], args.run_id)
        return 0
    if not args.run:
        raise ValueError("name the part with --run")
    process = load_v2_process(get_paths(), os.environ)
    script = Path(__file__).name
    return run_once(process.paths.job_records_dir, os.environ, script, lambda: run_part(args.run))


if __name__ == "__main__":
    sys.exit(main())
