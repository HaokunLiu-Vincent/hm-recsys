"""The start of every job of the union search (v2-s2-m3; torch side).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on its state
root, after copying its inputs to the local disk and checking them (hmrec.local_inputs). It
runs on the CPU: the union search trains nothing.

Torch side (torch's thread count is set here); no lightgbm.
"""

from collections.abc import Mapping

import torch

from hmrec.config import load_preprocess_config
from hmrec.data.folds import load_fold_manifest
from hmrec.git_state import git_state
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths
from hmrec.recall_diagnosis.context import (
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.run_records import RunStamp
from hmrec.union_search.context import UnionRun, stage2_paths
from hmrec.union_search.settings import load_union_settings


def start_union_run(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> UnionRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process with a v2 state root.
    """
    process = load_v2_process(project, environment)
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    settings = load_union_settings(local.union_search_config_file)
    torch.set_num_threads(process.base.num_threads)
    return UnionRun(
        paths=local,
        stage2=stage2_paths(local, settings),
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(local.preprocess_config_file),
        settings=settings,
        manifest=load_fold_manifest(local.fold_manifest_file),
        stamp=stamp,
        run_id=new_run_id(part),
        script=script,
    )
