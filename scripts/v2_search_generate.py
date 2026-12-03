"""CLI for v2-s2-m0: generate every file of the recall search for D weeks (a v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m0-recall \
        --milestone v2-s2-m0 --name s2m0-generate-d1 --week D1 -- \
        python scripts/v2_search_generate.py --folds D1 --scratch-state scratch/s2m0-search

One job per D week (docs/decisions.md 2026-12-03, decision 7; up to three side by side on
the state: every output and table of a week's job is the week's own). For each week it runs
the steps of hmrec.recall_search.generate.week_steps (R6's vectors, the deeper R1, R6's two
pools, every configuration of R7-R11), each in its own process. R6's vectors, R1 and the
defaults go to the job's state; the other configurations to --scratch-state (the selected
ones are kept by the evaluation, and the scratch state is deleted after its records are in
results/). A step whose record exists
is skipped, so the same command resumes a run that stopped (a new job). A container of the
same job that is started again after the work ended exits at once (hmrec.job_once). The
inputs are copied to the local disk and checked first, the departments table included
(configs/v2/article_departments_manifest.json). Reads no label. Runs only as a v2 job, from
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
from dataclasses import replace  # noqa: E402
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
from hmrec.recall_search.settings import (  # noqa: E402
    load_search_settings,
    scratch_key,
    week_steps,
)
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_search_generate")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The recall search's files (a v2 job).")
    parser.add_argument("--folds", nargs="+", help="D weeks (default: the settings' folds)")
    parser.add_argument("--steps", nargs="+", help="steps (default: every step of the week)")
    parser.add_argument(
        "--one", nargs=2, metavar=("FOLD", "STEP"), help="run ONE step in this process"
    )
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    parser.add_argument(
        "--scratch-state", required=True, help="scratch/<name>: the non-default configurations"
    )
    return parser.parse_args()


def run_one(fold: str, step: str, run_id: str, stamp: RunStamp, scratch: str) -> None:
    """One step in this process (the torch side is imported only here)."""
    from hmrec.recall_search.generate import (  # noqa: PLC0415  (torch only in a step process)
        SearchRun,
        departments_key,
        run_search_step,
    )

    process = load_v2_process(get_paths(), os.environ)
    paths = process.paths
    run = SearchRun(
        paths=paths,
        scratch_paths=replace(paths, state_root=paths.other_state_root(scratch_key(scratch))),
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file),
        settings=load_search_settings(paths.recall_search_config_file),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        departments_file=paths.inputs_file(departments_key(paths)),
        stamp=stamp,
        run_id=run_id,
    )
    run_search_step(run, fold, step)


def run_job(args: argparse.Namespace, project: ProjectPaths, process: V2Process) -> int:
    """Every step of the weeks in its own process; return 1 if a step stopped."""
    commit, dirty = git_state(project.project_root, project.results_root)
    require_committed(RunStamp(commit, dirty))
    settings = load_search_settings(process.paths.recall_search_config_file)
    folds = args.folds or list(settings.folds)
    steps = args.steps or week_steps(settings)
    run_id = new_run_id(f"search-{'-'.join(folds)}")
    LOGGER.info(
        "run %s: %s, %d steps; runtime %s", run_id, folds, len(steps), process.runtime.columns()
    )
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    # The steps get no job key: only this process runs through hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(local.inputs_root),
    }
    script = Path(__file__).resolve()
    extra = ["--scratch-state", scratch_key(args.scratch_state)]
    if not run_steps_in_processes(script, run_id, folds, steps, environment, extra):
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
        run_one(args.one[0], args.one[1], args.run_id, stamp, args.scratch_state)
        return 0
    return run_once(
        process.paths.job_records_dir,
        os.environ,
        Path(__file__).name,
        lambda: run_job(args, project, process),
    )


if __name__ == "__main__":
    sys.exit(main())
