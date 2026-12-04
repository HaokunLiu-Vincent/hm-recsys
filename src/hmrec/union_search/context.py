"""What every job of the union search holds (v2-s2-m3; docs/proposal.md §5.6).

The curve job runs on its own state root (scratch/s2m3-union) and reads, never writes, the
stage-2 state (settings.stage2_state). The job of R6 at 1,000 runs on the stage-2 state and
writes there only its new files.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig
from hmrec.data.folds import FoldManifest
from hmrec.paths import RecallDiagnosisPaths
from hmrec.run_records import RunStamp
from hmrec.union_search.settings import UnionSettings
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class UnionRun:
    """One job of the union search.

    Attributes:
        paths: The inputs (the local copy) and the job's state root.
        stage2: The same inputs with the stage-2 state root.
        base: configs/base.yaml with the v2 runtime (threads, memory line).
        runtime: The v2 runtime of the job.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/union_search.yaml.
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
    settings: UnionSettings
    manifest: FoldManifest
    stamp: RunStamp
    run_id: str
    script: str


def stage2_paths(paths: RecallDiagnosisPaths, settings: UnionSettings) -> RecallDiagnosisPaths:
    """The job's paths with the stage-2 state root of settings.stage2_state."""
    return replace(paths, state_root=paths.other_state_root(settings.stage2_state))
