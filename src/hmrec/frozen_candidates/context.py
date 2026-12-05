"""What every job of part C holds (v2-s2-m3; docs/proposal.md §5.6).

A job runs on the candidates' state (states/s2m3-candidates) and reads, never writes, the
stage-2 state (the lock's stage2_state: the models where the chains start, the D weeks' query
lists) and the state of part A's second run (the lock's ceiling_state: the D weeks' files).

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig
from hmrec.data.folds import FoldManifest
from hmrec.frozen_candidates.lock import RecallLock
from hmrec.frozen_candidates.settings import FrozenSettings
from hmrec.paths import RecallDiagnosisPaths
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class FrozenRun:
    """One job of part C.

    Attributes:
        paths: The inputs (the local copy) and the candidates' state root.
        stage2: The same inputs with the stage-2 state root (read only).
        base: configs/base.yaml with the v2 runtime.
        runtime: The v2 runtime of the job.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/frozen_candidates.yaml.
        lock: configs/v2/recall.lock.yaml.
        manifest: The fold manifest.
        device: "cpu" or "cuda".
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the records).
    """

    paths: RecallDiagnosisPaths
    stage2: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: FrozenSettings
    lock: RecallLock
    manifest: FoldManifest
    device: str
    stamp: RunStamp
    run_id: str
    script: str


def stage2_paths(paths: RecallDiagnosisPaths, lock: RecallLock) -> RecallDiagnosisPaths:
    """The job's paths with the stage-2 state root of the lock (read only)."""
    return replace(paths, state_root=paths.other_state_root(lock.stage2_state))


def ceiling_paths(run: FrozenRun) -> RecallDiagnosisPaths:
    """The job's paths with the state root of part A's second run (read only).

    Raises:
        ValueError: If the lock names no such state.
    """
    if not run.lock.ceiling_state:
        raise ValueError("the lock names no state of the D weeks' files (source.ceiling_state)")
    return replace(run.paths, state_root=run.paths.other_state_root(run.lock.ceiling_state))
