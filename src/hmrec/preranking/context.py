"""What every job and step of v2-s3-m0 holds (docs/proposal.md §5.7).

A job runs on the state of stage 3 (configs/v2/preranking.yaml: state) and reads, never writes,
two other states:

    candidates   the lock's frozen candidates (states/s2m3-candidates): the six channels of
                 every week at their locked quotas, the weeks' query lists, v2's R6 vectors and
                 R5's factors of the F weeks
    stage2       the lock's stage-2 state (states/s2m0-recall): v2's R6 and R12 vectors of the D
                 weeks, and R12's chain start (the model that predicts D4)

The code of part C of v2-s2-m3 is reused by import (R5's fit, R12's chain and its vectors)
through frozen_view, a FrozenRun whose state root is stage 3's state, so nothing it writes
goes to the candidates' state.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace

from hmrec.config import BaseConfig, PreprocessConfig
from hmrec.data.folds import FoldManifest
from hmrec.frozen_candidates.context import FrozenRun, stage2_paths
from hmrec.frozen_candidates.lock import ChainModel, RecallLock, read_chains
from hmrec.frozen_candidates.settings import FrozenSettings
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.columns import TableColumns
from hmrec.preranking.settings import PrerankSettings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime

R12_CHAIN = "r12"
CATEGORY_CODES_KEY = "artifacts/features/category_codes.json"


@dataclass(frozen=True)
class PrerankRun:
    """One job or step of v2-s3-m0.

    Attributes:
        paths: The inputs (the local copy) and stage 3's state root.
        candidates: The same inputs with the candidates' state root (read only).
        stage2: The same inputs with the stage-2 state root (read only).
        base: configs/base.yaml with the v2 runtime.
        runtime: The v2 runtime of the job.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/preranking.yaml.
        columns: configs/v2/preranking_columns.yaml.
        lock: configs/v2/recall.lock.yaml.
        frozen: configs/v2/frozen_candidates.yaml (the chains' update weeks).
        manifest: The fold manifest.
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the records).
    """

    paths: RecallDiagnosisPaths
    candidates: RecallDiagnosisPaths
    stage2: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: PrerankSettings
    columns: TableColumns
    lock: RecallLock
    frozen: FrozenSettings
    manifest: FoldManifest
    stamp: RunStamp
    run_id: str
    script: str


def other_paths(paths: RecallDiagnosisPaths, state: str) -> RecallDiagnosisPaths:
    """The same inputs with another state root of the bucket (read only)."""
    return replace(paths, state_root=paths.other_state_root(state))


def candidates_paths(
    paths: RecallDiagnosisPaths, settings: PrerankSettings
) -> RecallDiagnosisPaths:
    """The paths of the candidates' state (read only)."""
    return other_paths(paths, settings.candidates_state)


def r12_chain(lock: RecallLock) -> ChainModel:
    """R12's kept chain: the lock lists it outside the union, with its model and update.

    Raises:
        KeyError: If the lock has no R12 entry with a model.
    """
    chains = read_chains(lock.not_candidates or {})
    return chains[R12_CHAIN]


def frozen_view(run: PrerankRun) -> FrozenRun:
    """Part C's context with stage 3's state as its state root (see the module docstring).

    The chain's weeks are those the continued chain predicts (r12_chain_weeks), so its updates
    are on the week before each: D4, F1, F2, F3.
    """
    settings = replace(run.frozen, weeks=run.settings.r12_chain_weeks, state=run.settings.state)
    return FrozenRun(
        paths=run.paths, stage2=stage2_paths(run.paths, run.lock), base=run.base,
        runtime=run.runtime, preprocess=run.preprocess, settings=settings, lock=run.lock,
        manifest=run.manifest, device=run.runtime.device, stamp=run.stamp, run_id=run.run_id,
        script=run.script,
    )  # fmt: skip
