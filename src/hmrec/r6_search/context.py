"""What every job of the search of R6 holds (v2-s2-m1; docs/proposal.md §5.4).

A job runs on the search's state root (scratch/s2m1-r6) and reads, never writes, the
stage-2 state of v2-s2-m0 (settings.stage2_state): the D weeks' query lists, the five v1
channels' frozen files and v1's R6 files at 700.

v1's locked R6 configuration comes from hmrec.recall.locked (the scripts read it there);
this module only holds it.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig, TwoTowerConfig
from hmrec.data.folds import FoldManifest
from hmrec.locks import TwoTowerLock
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.settings import R6SearchSettings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class SearchRun:
    """One job of the search.

    Attributes:
        paths: The inputs (the local copy) and the search's state root.
        stage2: The same inputs with the stage-2 state root (read only).
        base: configs/base.yaml with the v2 runtime (threads, memory line).
        runtime: The v2 runtime of the job.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/r6_search.yaml.
        manifest: The fold manifest.
        lock: configs/locks/twotower.lock.yaml (read through hmrec.recall.locked).
        lock_config: The locked R6 configuration (the lock's channel config).
        device: "cpu" or "cuda" (the v2 runtime's device).
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the records).
    """

    paths: RecallDiagnosisPaths
    stage2: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: R6SearchSettings
    manifest: FoldManifest
    lock: TwoTowerLock
    lock_config: TwoTowerConfig
    device: str
    stamp: RunStamp
    run_id: str
    script: str


def stage2_paths(paths: RecallDiagnosisPaths, settings: R6SearchSettings) -> RecallDiagnosisPaths:
    """The job's paths with the stage-2 state root of settings.stage2_state (read only)."""
    return replace(paths, state_root=paths.other_state_root(settings.stage2_state))


def previous_fold(manifest: FoldManifest, fold: str) -> str:
    """The week before `fold` in the manifest (the week a weekly update trained on).

    Raises:
        ValueError: If `fold` is the first week.
    """
    names = [item.name for item in manifest.folds]
    position = names.index(fold)
    if position == 0:
        raise ValueError(f"{fold} is the first week of the manifest; no week comes before it")
    return names[position - 1]
