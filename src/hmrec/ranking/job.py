"""The start of every job and step process of v2-s4-m0 (docs/proposal.md §5.10).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on stage 4's
state. The job's process copies its inputs to the local disk and checks them
(start_ranking_job); a step process is started with the inputs root of that copy and builds the
same context without copying again (ranking_step_run).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping

from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.preranking.job import prerank_run
from hmrec.preranking.prerank_lock import load_prerank_lock
from hmrec.ranking.columns import load_wide_columns
from hmrec.ranking.context import RankingRun
from hmrec.ranking.settings import load_ranking_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp


def ranking_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> RankingRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not stage 4's state of the settings, a week list names a
            week of the wrong phase, or the pre-ranker's lock is missing or does not match the
            settings (its depth, its cut, its state).
    """
    run_id, script = ids
    settings = load_ranking_settings(paths.ranking_config_file)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s4-m0 runs on {settings.state}, not on {paths.state_root}")
    stage3 = prerank_run(process, other_paths(paths, settings.prerank_state), stamp, ids)
    settings.check_weeks(stage3.manifest)
    lock = load_prerank_lock(paths.project_root / settings.prerank_lock)
    if lock is None:
        raise ValueError(f"{settings.prerank_lock} does not exist")
    if (lock.model.depth, lock.cut, lock.state) != (
        settings.v_tables.keep_depth, settings.cut, settings.search_state
    ):  # fmt: skip
        raise ValueError(f"the pre-ranker's lock ({lock.model.depth}, {lock.cut}, {lock.state}) "
                         "differs from configs/v2/ranking.yaml")  # fmt: skip
    return RankingRun(
        paths=paths, prerank_paths=other_paths(paths, settings.prerank_state),
        search_paths=other_paths(paths, settings.search_state), stage3=stage3,
        settings=settings, columns=load_wide_columns(paths.ranking_columns_file),
        prerank_lock=lock, base=process.base, runtime=process.runtime, stamp=stamp,
        run_id=run_id, script=script,
    )  # fmt: skip


def start_ranking_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> RankingRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on stage 4's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it for F3 (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return ranking_run(process, local, stamp, (new_run_id(part), script))


def ranking_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> RankingRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return ranking_run(process, process.paths, stamp, (run_id, script))


def require_machine(run: RankingRun, machine: str, device: str) -> None:
    """A job runs on its planned machine type and device (configs/v2/ranking.yaml).

    Raises:
        ValueError: If the job's machine type or device is another.
    """
    runtime = run.runtime
    if runtime.machine_type != machine or runtime.device != device:
        raise ValueError(f"this job runs on {machine} ({device}), not on {runtime.machine_type} "
                         f"({runtime.device})")  # fmt: skip
