"""The start of every job of the search of R6 (v2-s2-m1; torch side).

A job runs only as a v2 job (infra/operate.sh v2-submit), from committed code, on the
search's state root. It copies its inputs to the local disk and checks them first
(hmrec.local_inputs), reads v1's locked R6 configuration through hmrec.recall.locked, and
takes its device from the v2 runtime (cuda on the GPU profile, else the CPU).

Torch side; no lightgbm.
"""

from collections.abc import Mapping
from dataclasses import replace

import torch

from hmrec.config import load_preprocess_config, parse_twotower_config
from hmrec.data.folds import load_fold_manifest
from hmrec.git_state import git_state
from hmrec.gpu_compute.device import torch_device
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths
from hmrec.r6_search.context import SearchRun, stage2_paths
from hmrec.r6_search.settings import load_r6_search_settings
from hmrec.recall.locked import load_locked_recall
from hmrec.recall_diagnosis.context import (
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.run_records import RunStamp


def start_search_run(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> SearchRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Args:
        project: The repository's paths.
        environment: The process environment (the v2 runtime, the roots).
        part: What the job does, for the run id (e.g. "train-baseline").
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
    # The departments table too: part D generates R7 again with v2-s2-m0's inputs.
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    settings = load_r6_search_settings(local.r6_search_config_file)
    lock = load_locked_recall(local).twotower
    device = torch_device(process.runtime)
    torch.set_num_threads(process.base.num_threads)
    return SearchRun(
        paths=local,
        stage2=stage2_paths(local, settings),
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(local.preprocess_config_file),
        settings=settings,
        manifest=load_fold_manifest(local.fold_manifest_file),
        lock=lock,
        lock_config=parse_twotower_config(lock.channel.config),
        device=device.type,
        stamp=stamp,
        run_id=new_run_id(part),
        script=script,
    )


def with_state(run: SearchRun, state_root_key: str) -> SearchRun:
    """The same run on another state root of the bucket (part D writes the stage-2 state)."""
    return replace(
        run, paths=replace(run.paths, state_root=run.paths.other_state_root(state_root_key))
    )
