"""CLI for v2-s2-m0: evaluate the recall search on D1-D4 (a v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes <limit> --state states/s2m0-recall \
        --milestone v2-s2-m0 --name s2m0-evaluate -- \
        python scripts/v2_search_evaluate.py --scratch-state scratch/s2m0-search
    ... --name s2m0-keep -- python scripts/v2_search_evaluate.py \
        --scratch-state scratch/s2m0-search --keep-only <configuration>

After the four generation jobs: reads the label sets of D1-D4 (each read recorded first in
{state}/results/label_access.csv; D weeks only), measures every file, applies the search
rule, checks the deeper R1 and R6 against v2-s1-m1's files, and writes the tables of
hmrec.recall_search.evaluate into {state}/results/ once. The selected configurations that
are not defaults are then copied from the scratch state into the job's state
(search_kept.csv). --keep-only copies one configuration
the user chose after the evaluation (a channel the rule left to the user), and evaluates
nothing. Runs alone on the state, through hmrec.job_once. The inputs are copied to the
local disk and checked first.

Exit code 0: the tables were written.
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

from hmrec.config import load_preprocess_config, load_selection_rule  # noqa: E402
from hmrec.data.folds import load_fold_manifest  # noqa: E402
from hmrec.git_state import git_state  # noqa: E402
from hmrec.gpu_compute.settings import load_gpu_compute_settings  # noqa: E402
from hmrec.job_once import run_once  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import ProjectPaths, get_paths  # noqa: E402
from hmrec.recall_diagnosis.context import (  # noqa: E402
    V2Process,
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.recall_search.evaluate import EvaluationRun, keep_only, run_evaluation  # noqa: E402
from hmrec.recall_search.settings import load_search_settings, scratch_key  # noqa: E402
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_search_evaluate")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate the recall search (a v2 job).")
    parser.add_argument(
        "--scratch-state", required=True, help="scratch/<name>: the non-default configurations"
    )
    parser.add_argument("--keep-only", help="keep this configuration only; evaluate nothing")
    return parser.parse_args()


def run_job(args: argparse.Namespace, project: ProjectPaths, process: V2Process) -> int:
    """Evaluate (or keep one configuration) once, from a committed tree; return 0 when done."""
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    scratch = replace(local, state_root=local.other_state_root(scratch_key(args.scratch_state)))
    run = EvaluationRun(
        paths=local,
        scratch_paths=scratch,
        settings=load_search_settings(local.recall_search_config_file),
        rule=load_selection_rule(local.selection_rule_file),
        preprocess=load_preprocess_config(local.preprocess_config_file),
        manifest=load_fold_manifest(local.fold_manifest_file),
        runtime=process.runtime,
        stamp=stamp,
        run_id=new_run_id("search-evaluate"),
        script=Path(__file__).name,
    )
    if args.keep_only:
        for row in keep_only(run, args.keep_only):
            LOGGER.info("kept %s of %s (sha256 %s)", row["name"], row["week"], row["sha256"])
        return 0
    for name, path in run_evaluation(run).items():
        LOGGER.info("%s: %s", name, path)
    return 0


def main() -> int:
    """Evaluate once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    process = load_v2_process(project, os.environ)
    return run_once(
        process.paths.job_records_dir,
        os.environ,
        Path(__file__).name,
        lambda: run_job(args, project, process),
    )


if __name__ == "__main__":
    sys.exit(main())
