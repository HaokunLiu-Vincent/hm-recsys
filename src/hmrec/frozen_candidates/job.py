"""The start of every job and step process of part C (v2-s2-m3; docs/proposal.md §5.6).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on the
candidates' state. The job's process copies its inputs to the local disk and checks them
(start_frozen_job); a step process of a week job is started with the inputs root of that copy
and builds the same context without copying again (frozen_step_run). The chain jobs run on the
T4 (the device of the v2 runtime); the week jobs and the check on the CPU.

This module imports neither polars, torch nor lightgbm: the device is checked on the torch
side (hmrec.gpu_compute.device.torch_device).
"""

from collections.abc import Mapping

from hmrec.config import load_preprocess_config
from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.context import FrozenRun, stage2_paths
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.git_state import git_state
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.recall_diagnosis.context import (
    V2Process,
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.run_records import RunStamp


def committed_stamp(project: ProjectPaths) -> RunStamp:
    """The commit of the code.

    Raises:
        RuntimeError: On uncommitted code.
    """
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    return stamp


def frozen_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> FrozenRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not the candidates' state of the settings.
    """
    run_id, script = ids
    settings = load_frozen_settings(paths.frozen_candidates_config_file)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"part C runs on {settings.state}, not on {paths.state_root}")
    lock = load_recall_lock(paths.recall_lock_file)
    return FrozenRun(
        paths=paths, stage2=stage2_paths(paths, lock), base=process.base,
        runtime=process.runtime, preprocess=load_preprocess_config(paths.preprocess_config_file),
        settings=settings, lock=lock, manifest=load_fold_manifest(paths.fold_manifest_file),
        device=process.runtime.device, stamp=stamp, run_id=run_id, script=script,
    )  # fmt: skip


def start_frozen_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> FrozenRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on the candidates' state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return frozen_run(process, local, stamp, (new_run_id(part), script))


def frozen_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> FrozenRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return frozen_run(process, process.paths, stamp, (run_id, script))
