"""The start of every job of the search of R12 (v2-s2-m2; torch side).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on its
state root. It copies its inputs to the local disk and checks them first
(hmrec.local_inputs) and takes its device from the v2 runtime (cuda on the GPU profile,
else the CPU). It is hmrec.r6_search.job without R6's lock: R12 has none.

Torch side; no lightgbm.
"""

from collections.abc import Mapping

import torch

from hmrec.config import load_preprocess_config
from hmrec.data.folds import load_fold_manifest
from hmrec.git_state import git_state
from hmrec.gpu_compute.device import torch_device
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths
from hmrec.r12_search.context import R12Run, stage2_paths
from hmrec.r12_search.settings import load_r12_search_settings
from hmrec.recall_diagnosis.context import (
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.run_records import RunStamp


def start_r12_run(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> R12Run:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Args:
        project: The repository's paths.
        environment: The process environment (the v2 runtime, the roots).
        part: What the job does, for the run id (e.g. "train-sasrec_id_h20").
        script: The script's file name.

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
    settings = load_r12_search_settings(local.r12_search_config_file)
    device = torch_device(process.runtime)
    torch.set_num_threads(process.base.num_threads)
    return R12Run(
        paths=local,
        stage2=stage2_paths(local, settings),
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(local.preprocess_config_file),
        settings=settings,
        manifest=load_fold_manifest(local.fold_manifest_file),
        device=device.type,
        stamp=stamp,
        run_id=new_run_id(part),
        script=script,
    )
