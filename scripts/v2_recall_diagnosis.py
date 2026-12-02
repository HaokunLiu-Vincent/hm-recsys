"""CLI for v2-s1-m1 part C: the recall diagnosis tables of D1-D4 (a v2 job).

    bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 \
        --threads all --timeout-minutes 120 --state states/<name> \
        --milestone v2-s1-m1 --name s1m1-diagnosis -- python scripts/v2_recall_diagnosis.py

Reads the files part B wrote into the same state, the D weeks' answers (D labels only,
each read recorded first in {state}/results/label_access.csv), and writes the five
tables of hmrec.recall_diagnosis.tables into {state}/results/ once, plus a row of
recall_diagnosis_runs.csv. Runs only as a v2 job, from committed code, and once per
job: a container that is started again after the work ended exits at once
(hmrec.job_once).

The comparison with v1's D-week record runs on the laptop, from a copy of the tables
(scripts/v2_recall_prefix_check.py).
"""

# Thread setup. This MUST run before polars (or any hmrec module that imports
# polars) is imported: polars reads POLARS_MAX_THREADS only once, at import time.
from hmrec.threads import configure_polars_threads

configure_polars_threads()

import logging  # noqa: E402  (after the thread setup above, see comment)
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.config import load_preprocess_config  # noqa: E402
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
from hmrec.recall_diagnosis.evaluate import DiagnosisRun, run_diagnosis  # noqa: E402
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings  # noqa: E402
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_recall_diagnosis")


def run_job(project: ProjectPaths, process: V2Process) -> int:
    """Write the five tables of part C; return the exit code."""
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    # v2-s1-m2, part C: the inputs are copied to the local disk, checked, and read there.
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    paths, _ = use_local_inputs(process.paths, folder)
    run = DiagnosisRun(
        paths=paths,
        runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file),
        settings=load_recall_diagnosis_settings(paths.recall_diagnosis_config_file),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=stamp,
        run_id=new_run_id("diagnosis"),
        script=Path(__file__).name,
    )
    LOGGER.info("run %s; runtime %s", run.run_id, process.runtime.columns())
    for name, path in run_diagnosis(run).items():
        LOGGER.info("%s -> %s", name, path)
    return 0


def main() -> int:
    """Write the tables once per job (hmrec.job_once); return the exit code."""
    setup_logging(logging.INFO)
    project = get_paths()
    process = load_v2_process(project, os.environ)
    return run_once(
        process.paths.job_records_dir,
        os.environ,
        Path(__file__).name,
        lambda: run_job(project, process),
    )


if __name__ == "__main__":
    sys.exit(main())
