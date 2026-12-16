"""CLI for v2-s5-m3, the depth-1,500 follow-up: one part (a v2 job on the CPU).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s5m3-depth \
        --milestone v2-s5-m3 --name s5m3-<part> --part <part> -- \
        python scripts/v2_depth.py --run <part>

ADDED AFTER THE T WEEKS WERE OPENED; ONE CONFIGURATION; REPORTED ONLY. A part is one of
configs/v2/depth_followup.yaml: the control check at 800 (c-*), then the runs at 1,500, then the
two evaluations. The job runs the part only if the walk (hmrec.depth_followup.plan) names it as
runnable now. Its side (torch, LightGBM or neither) is imported inside the job only. A week part
runs each step in its own process (--one). Runs once per job (hmrec.job_once), from committed
code.

Exit code 0: the part's tables are written.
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

from hmrec.depth_followup.context import DepthRun, depth_step_run, start_depth_job  # noqa: E402
from hmrec.depth_followup.job import finish_part, start_part  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_depth")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of v2-s5-m3.")
    parser.add_argument("--run", help="the part's name (the job's part)")
    parser.add_argument("--one", nargs=2, metavar=("WEEK", "STEP"),
                        help="run ONE step of a week part in this process")  # fmt: skip
    parser.add_argument("--part", help="the part a --one step belongs to")
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(part: str, week: str, step: str, run_id: str) -> None:
    """One step of a week part in this process (the torch side is imported only here)."""
    run = depth_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    from hmrec.depth_followup.week import run_week_step  # noqa: PLC0415

    run_week_step(run, part, week, step)


def week_part(run: DepthRun, name: str) -> bool:
    """Every step of the part's weeks in its own process, then the part's checks."""
    from hmrec.depth_followup.week import finish_part as finish_steps  # noqa: PLC0415
    from hmrec.depth_followup.week import week_steps_of  # noqa: PLC0415

    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {**without_job_key(os.environ),
                   PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root)}  # fmt: skip
    script = Path(__file__).resolve()
    view = run.view(name)
    for week in run.settings.part(name).weeks:
        steps = week_steps_of(view, week)
        if not run_steps_in_processes(script, run.run_id, [week], steps, environment,
                                      ["--part", name]):  # fmt: skip
            return False
    finish_steps(run, name)
    return True


def run_part(run: DepthRun, name: str) -> bool:
    """The part's work, its side imported here; False if a step process stopped."""
    kind = name.removeprefix("c-").split("-")[0]
    if kind == "week":
        return week_part(run, name)
    if kind == "prerank":
        from hmrec.depth_followup.prerank import run_prerank_part  # noqa: PLC0415

        run_prerank_part(run, name)
    elif kind == "panels":
        from hmrec.depth_followup.prerank import run_panels_f  # noqa: PLC0415

        run_panels_f(run, name)
    elif kind == "wide":
        from hmrec.depth_followup.wide import run_wide_part  # noqa: PLC0415

        run_wide_part(run, name)
    elif kind == "samples":
        from hmrec.depth_followup.samples import run_samples_part  # noqa: PLC0415

        run_samples_part(run, name)
    elif kind == "lgb":
        from hmrec.depth_followup.lgb import run_lgb_part  # noqa: PLC0415

        run_lgb_part(run, name)
    else:
        run_evaluation_part(run, name)
    return True


def run_evaluation_part(run: DepthRun, name: str) -> None:
    """c-compare, eval-V or eval-T (the plain side)."""
    from hmrec.depth_followup import evaluate  # noqa: PLC0415

    if name == "c-compare":
        evaluate.run_control_compare(run, name)
    elif name in ("eval-V", "eval-T"):
        evaluate.run_eval_part(run, name)
    else:
        raise ValueError(f"configs/v2/depth_followup.yaml names no part {name!r}")


def run_job(name: str) -> int:
    """The part; return 0 when its row is written, 1 if a step process stopped."""
    run = start_depth_job(get_paths(), os.environ, name, Path(__file__).name)
    start_part(run, name)
    LOGGER.info("run %s: part %s at depth %d; runtime %s", run.run_id, name,
                run.settings.part(name).depth, run.main.runtime.columns())  # fmt: skip
    if not run_part(run, name):
        return 1
    finish_part(run, name)
    LOGGER.info("part %s finished", name)
    return 0


def main() -> int:
    """Run one step (--one), or one part once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    if args.one is not None:
        if not args.run_id or not args.part:
            raise ValueError("--one needs --run-id and --part")
        run_one(args.part, args.one[0], args.one[1], args.run_id)
        return 0
    if not args.run:
        raise ValueError("give --run <part> or --one WEEK STEP --part <part>")
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name,
                    lambda: run_job(args.run))  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
