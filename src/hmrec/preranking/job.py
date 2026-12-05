"""The start of every job and step process of v2-s3-m0 (docs/proposal.md §5.7).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on stage 3's
state. The job's process copies its inputs to the local disk and checks them
(start_prerank_job); a step process is started with the inputs root of that copy and builds
the same context without copying again (prerank_step_run).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping

from hmrec.config import load_preprocess_config
from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.context import stage2_paths
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.columns import load_table_columns
from hmrec.preranking.context import PrerankRun, candidates_paths
from hmrec.preranking.settings import load_prerank_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp


def prerank_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> PrerankRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not stage 3's state of the settings, or a week list names a
            week of the wrong phase.
    """
    run_id, script = ids
    settings = load_prerank_settings(paths.preranking_config_file)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s3-m0 runs on {settings.state}, not on {paths.state_root}")
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings.check_weeks(manifest)
    lock = load_recall_lock(paths.recall_lock_file)
    return PrerankRun(
        paths=paths, candidates=candidates_paths(paths, settings),
        stage2=stage2_paths(paths, lock), base=process.base, runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file), settings=settings,
        columns=load_table_columns(paths.preranking_columns_file), lock=lock,
        frozen=load_frozen_settings(paths.frozen_candidates_config_file), manifest=manifest,
        stamp=stamp, run_id=run_id, script=script,
    )  # fmt: skip


def start_prerank_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> PrerankRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on stage 3's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return prerank_run(process, local, stamp, (new_run_id(part), script))


def prerank_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> PrerankRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return prerank_run(process, process.paths, stamp, (run_id, script))
