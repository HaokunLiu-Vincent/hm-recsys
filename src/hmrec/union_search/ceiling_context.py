"""What every job and step process of part A's second run holds (v2-s2-m3; docs/proposal.md §5.6).

The second run works on its own state root (configs/v2/union_ceiling.yaml: scratch/s2m3-ceiling)
and reads, never writes, the stage-2 state (the D weeks' query lists, the vectors of R6 and R12,
the old files it compares with). A job's process copies its inputs to the local disk and checks
them (start_ceiling_job); a step process of a week job is started with the inputs root of that
copy and builds the same context without copying again (ceiling_step_run). Every job runs on
the CPU.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig, load_preprocess_config
from hmrec.data.folds import Fold, FoldManifest, load_fold_manifest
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
from hmrec.recall_diagnosis.settings import D_PHASE
from hmrec.run_records import RunStamp
from hmrec.union_search.ceiling_settings import (
    CeilingSettings,
    allocation_settings,
    load_ceiling_settings,
)
from hmrec.union_search.settings import UnionSettings, load_union_settings
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class CeilingRun:
    """One job or step process of the second run.

    Attributes:
        paths: The inputs (the local copy) and the run's state root.
        stage2: The same inputs with the stage-2 state root (read only).
        base: configs/base.yaml with the v2 runtime (threads, memory line).
        runtime: The v2 runtime of the process.
        preprocess: configs/preprocess.yaml.
        union: configs/v2/union_search.yaml (the first run's settings, unchanged).
        ceiling: configs/v2/union_ceiling.yaml.
        allocation: The first run's settings with every channel up to the ceiling
            (hmrec.union_search.ceiling_settings.allocation_settings).
        manifest: The fold manifest.
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the records).
    """

    paths: RecallDiagnosisPaths
    stage2: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    union: UnionSettings
    ceiling: CeilingSettings
    allocation: UnionSettings
    manifest: FoldManifest
    stamp: RunStamp
    run_id: str
    script: str


def committed_stamp(project: ProjectPaths) -> RunStamp:
    """The commit of the code.

    Raises:
        RuntimeError: On uncommitted code.
    """
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    return stamp


def ceiling_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> CeilingRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not the second run's state of the settings.
    """
    run_id, script = ids
    ceiling = load_ceiling_settings(paths.union_ceiling_config_file)
    if paths.state_root != paths.other_state_root(ceiling.state):
        raise ValueError(
            f"the second run of part A runs on {ceiling.state}, not on {paths.state_root}"
        )
    union = load_union_settings(paths.union_search_config_file)
    stage2 = replace(paths, state_root=paths.other_state_root(ceiling.stage2_state))
    return CeilingRun(
        paths=paths, stage2=stage2, base=process.base, runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file), union=union,
        ceiling=ceiling, allocation=allocation_settings(union, ceiling),
        manifest=load_fold_manifest(paths.fold_manifest_file), stamp=stamp, run_id=run_id,
        script=script,
    )  # fmt: skip


def start_ceiling_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> CeilingRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on the second run's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return ceiling_run(process, local, stamp, (new_run_id(part), script))


def ceiling_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> CeilingRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return ceiling_run(process, process.paths, stamp, (run_id, script))


def require_ceiling_week(run: CeilingRun, name: str) -> Fold:
    """A D week of the second run.

    Raises:
        KeyError: If the manifest has no such fold.
        ValueError: If it is not a D week of configs/v2/union_ceiling.yaml.
    """
    fold = run.manifest.get(name)
    if fold.phase != D_PHASE or name not in run.ceiling.folds:
        raise ValueError(f"the second run of part A works on {run.ceiling.folds}, not on {name}")
    return fold
