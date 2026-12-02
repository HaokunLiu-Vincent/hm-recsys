"""CLI for v2-s1-m1 part B: the six v1 channels on D1-D4 at maximum cutoffs (a v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 120 --state states/<name> \
        --milestone v2-s1-m1 --name s1m1-generate -- python scripts/v2_recall_generate.py

For every D week of configs/v2/recall_diagnosis.yaml (or --folds) it runs the steps
queries, r1_popularity ... r6_twotower (or --steps), each in its own process
(hmrec.recall_diagnosis.generate). A step whose record exists is skipped, so the same
command resumes a run that stopped (a new job). A container of the same job that is
started again after the work ended exits at once (hmrec.job_once). Runs only as a v2
job, from committed code: the
roots, the runtime and the state root come from the environment
(hmrec.recall_diagnosis.context).

Outputs: {state}/recall/{fold}/, {state}/results/recall_generation.csv and
label_access.csv (the query lists are built from the D weeks' purchases; no label set
is kept).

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

from hmrec.config import load_preprocess_config  # noqa: E402
from hmrec.data.folds import load_fold_manifest  # noqa: E402
from hmrec.git_state import git_state  # noqa: E402
from hmrec.gpu_compute.settings import load_gpu_compute_settings  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE, ProjectPaths, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import (  # noqa: E402
    V2Process,
    load_v2_process,
    new_run_id,
    require_committed,
    run_steps_in_processes,
    use_local_inputs,
)
from hmrec.recall_diagnosis.records import STEPS  # noqa: E402
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings  # noqa: E402
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_recall_generate")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Part B of v2-s1-m1 (a v2 job).")
    parser.add_argument("--folds", nargs="+", help="D weeks (default: the settings' folds)")
    parser.add_argument("--steps", nargs="+", choices=STEPS, help="steps (default: all)")
    parser.add_argument(
        "--one", nargs=2, metavar=("FOLD", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def run_one(fold: str, step: str, run_id: str, stamp: RunStamp) -> None:
    """One step in this process (the torch side is imported only here)."""
    from hmrec.recall_diagnosis.generate import (  # noqa: PLC0415  (torch only in a step process)
        GenerationRun,
        run_generation_step,
    )

    project = get_paths()
    process = load_v2_process(project, os.environ)
    paths = process.paths
    run = GenerationRun(
        paths=paths,
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file),
        settings=load_recall_diagnosis_settings(paths.recall_diagnosis_config_file),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=stamp,
        run_id=run_id,
        script=Path(__file__).name,
    )
    run_generation_step(run, fold, step)


def run_job(args: argparse.Namespace, project: ProjectPaths, process: V2Process) -> int:
    """Every step of every week in its own process; return 1 if a step stopped."""
    commit, dirty = git_state(project.project_root, project.results_root)
    require_committed(RunStamp(commit, dirty))
    settings = load_recall_diagnosis_settings(process.paths.recall_diagnosis_config_file)
    folds = args.folds or list(settings.folds)
    steps = args.steps or list(STEPS)
    run_id = new_run_id("generate")
    LOGGER.info("run %s: %s x %s; runtime %s", run_id, folds, steps, process.runtime.columns())
    # v2-s1-m2, part C: the inputs are copied to the local disk once, checked, and the
    # step processes read them there.
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(local.inputs_root),
    }
    script = Path(__file__).resolve()
    if not run_steps_in_processes(script, run_id, folds, steps, environment):
        return 1
    LOGGER.info("run %s: every step finished; state %s", run_id, process.paths.state_root)
    return 0


def main() -> int:
    """Run one step (--one), or every step once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    process = load_v2_process(project, os.environ)
    if args.one is not None:
        if not args.run_id:
            raise ValueError("--one needs --run-id")
        commit, dirty = git_state(project.project_root, project.results_root)
        stamp = RunStamp(commit, dirty)
        require_committed(stamp)
        run_one(args.one[0], args.one[1], args.run_id, stamp)
        return 0
    return run_once(
        process.paths.job_records_dir,
        os.environ,
        Path(__file__).name,
        lambda: run_job(args, project, process),
    )


if __name__ == "__main__":
    sys.exit(main())
