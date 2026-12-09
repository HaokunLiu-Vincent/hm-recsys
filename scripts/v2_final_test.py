"""CLI for v2-s5-m0: one part of the stage-5 path (a v2 job on the CPU or the T4).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <machine> \
        --threads all --timeout-minutes <limit> --state states/s5m0-test \
        --milestone v2-s5-m0 --name s5m0-<part> --part <part> -- \
        python scripts/v2_final_test.py --run <part>

A part is one of configs/v2/final_test.yaml (the rehearsal's r-* on V4, then the T parts). The
job runs the part only if the walk (hmrec.final_test.plan) names it as runnable now: a part of a T
week only after the rehearsal of the evaluation passed. Its side (torch, LightGBM or neither) is
imported inside the job only. The candidates and week parts run each step in its own process
(--one). Runs once per job (hmrec.job_once), from committed code. No metric of a T week is
computed by any part.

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

from hmrec.final_test.context import (  # noqa: E402
    FinalTestRun,
    final_test_step_run,
    start_final_test_job,
)
from hmrec.final_test.job import finish_part, start_part  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import load_v2_process, run_steps_in_processes  # noqa: E402

LOGGER = get_logger("scripts.v2_final_test")
CANDIDATES, WEEK = "candidates", "week"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="One part of v2-s5-m0.")
    parser.add_argument("--run", help="the part's name (the job's part)")
    parser.add_argument("--one", nargs=2, metavar=("WEEK", "STEP"),
                        help="run ONE step in this process")  # fmt: skip
    parser.add_argument("--kind", choices=(CANDIDATES, WEEK), help="the --one step's kind")
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(kind: str, week: str, step: str, run_id: str) -> None:
    """One step in this process (the torch side is imported only here)."""
    run = final_test_step_run(get_paths(), os.environ, run_id, Path(__file__).name)
    if kind == CANDIDATES:
        from hmrec.final_test.candidates import run_candidate_step  # noqa: PLC0415

        run_candidate_step(run, week, step)
    else:
        from hmrec.final_test.week import run_week_step  # noqa: PLC0415

        run_week_step(run, week, step)


def stepped_part(run: FinalTestRun, name: str, kind: str) -> bool:
    """Every step of the part's weeks in its own process, then the part's checks."""
    if kind == CANDIDATES:
        from hmrec.final_test.candidates import candidate_steps  # noqa: PLC0415
        from hmrec.final_test.candidates import finish_part as finish_steps  # noqa: PLC0415
    else:
        from hmrec.final_test.week import finish_part as finish_steps  # noqa: PLC0415
        from hmrec.final_test.week import week_steps_of as candidate_steps  # noqa: PLC0415
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {**without_job_key(os.environ),
                   PIPELINE_INPUTS_ROOT_VARIABLE: str(run.paths.inputs_root)}  # fmt: skip
    script = Path(__file__).resolve()
    for week in run.settings.part(name).weeks:
        steps = candidate_steps(run, week)
        if not run_steps_in_processes(script, run.run_id, [week], steps, environment,
                                      ["--kind", kind]):  # fmt: skip
            return False
    finish_steps(run, name)
    return True


def run_part(run: FinalTestRun, name: str) -> bool:
    """The part's work, its side imported here; False if a step process stopped."""
    if name in ("r-candidates",) or name.startswith("candidates-"):
        return stepped_part(run, name, CANDIDATES)
    if name in ("r-week",) or name.startswith("week-"):
        return stepped_part(run, name, WEEK)
    if name in ("r-prerank", "prerank-T"):
        from hmrec.final_test.prerank import run_prerank_part  # noqa: PLC0415

        run_prerank_part(run, name)
    elif name == "r-wide" or name.startswith("wide-"):
        from hmrec.final_test.wide import run_wide_part  # noqa: PLC0415

        run_wide_part(run, name)
    elif name == "samples-T":
        from hmrec.final_test.samples import run_samples_part  # noqa: PLC0415

        run_samples_part(run, name)
    elif name == "r-lgb" or name.startswith("lgb-"):
        from hmrec.final_test.lgb import run_lgb_part  # noqa: PLC0415

        run_lgb_part(run, name)
    elif name == "r-dcn" or name.startswith("dcn-"):
        from hmrec.final_test.dcn import run_dcn_part  # noqa: PLC0415

        run_dcn_part(run, name)
    elif name in ("r-predictions", "predictions-T"):
        from hmrec.final_test.predictions import run_predictions_part  # noqa: PLC0415

        run_predictions_part(run, name)
    else:
        run_other_part(run, name)
    return True


def run_other_part(run: FinalTestRun, name: str) -> None:
    """The chains, the evaluation's rehearsal and the table of the T weeks."""
    if name in ("r-chain-r6", "r-chain-r12"):
        from hmrec.final_test import chains  # noqa: PLC0415

        (chains.rehearse_r6 if name.endswith("r6") else chains.rehearse_r12)(run, name)
    elif name in ("chain-r6", "chain-r12"):
        from hmrec.final_test.chains import run_t_chain  # noqa: PLC0415

        run_t_chain(run, name, name.removeprefix("chain-"))
    elif name == "r-eval":
        from hmrec.final_test.evaluate import rehearse  # noqa: PLC0415

        rehearse(run, name)
    elif name == "t-table":
        from hmrec.final_test.table import run_t_table  # noqa: PLC0415

        breaks = run_t_table(run, name)
        if breaks:
            raise ValueError(f"the table of the T weeks shows a gross break: {breaks}")
    else:
        raise ValueError(f"configs/v2/final_test.yaml names no part {name!r}")


def run_job(name: str) -> int:
    """The part; return 0 when its row is written, 1 if a step process stopped."""
    run = start_final_test_job(get_paths(), os.environ, name, Path(__file__).name)
    start_part(run, name)
    LOGGER.info("run %s: part %s; runtime %s", run.run_id, name, run.runtime.columns())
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
        if not args.run_id or not args.kind:
            raise ValueError("--one needs --run-id and --kind")
        run_one(args.kind, args.one[0], args.one[1], args.run_id)
        return 0
    if not args.run:
        raise ValueError("give --run <part> or --one WEEK STEP")
    process = load_v2_process(get_paths(), os.environ)
    return run_once(process.paths.job_records_dir, os.environ, Path(__file__).name,
                    lambda: run_job(args.run))  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
