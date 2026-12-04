"""What every job of the search of R12 holds (v2-s2-m2; docs/proposal.md §5.5).

A job runs on the search's state root (scratch/s2m2-r12) and reads, never writes, the
stage-2 state (settings.stage2_state): the D weeks' query lists, the five v1 channels'
frozen files and v2's R6 files. Part D runs on the stage-2 state and reads the search's.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig
from hmrec.data.folds import FoldManifest
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r12_search.settings import R12SearchSettings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class R12Run:
    """One job of the search.

    Attributes:
        paths: The inputs (the local copy) and the job's state root.
        stage2: The same inputs with the stage-2 state root.
        base: configs/base.yaml with the v2 runtime (threads, memory line).
        runtime: The v2 runtime of the job.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/r12_search.yaml.
        manifest: The fold manifest.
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
    settings: R12SearchSettings
    manifest: FoldManifest
    device: str
    stamp: RunStamp
    run_id: str
    script: str


def stage2_paths(paths: RecallDiagnosisPaths, settings: R12SearchSettings) -> RecallDiagnosisPaths:
    """The job's paths with the stage-2 state root of settings.stage2_state."""
    return replace(paths, state_root=paths.other_state_root(settings.stage2_state))


def with_state(run: R12Run, state_root_key: str) -> R12Run:
    """The same run on another state root of the bucket (part D reads the search's state)."""
    return replace(
        run, paths=replace(run.paths, state_root=run.paths.other_state_root(state_root_key))
    )
