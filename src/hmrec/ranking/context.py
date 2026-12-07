"""What every job and step of v2-s4-m0 holds (docs/proposal.md §5.10).

A job runs on stage 4's state (configs/v2/ranking.yaml: state) and reads, never writes, four
other states:

    candidates   the lock's frozen candidates (states/s2m3-candidates): the six channels of the
                 F and V weeks, the query lists, v2's R6 vectors and R5's factors
    stage2       the stage-2 state (states/s2m0-recall): R12's settings and tables
    prerank      stage 3's state (states/s3m0-prerank): the F tables and samples, the F weeks'
                 sources, and R12's chain up to the model that predicts F4
    search       the pre-ranker's state (states/s3m1-search): the lock's models and F panels

Stage 3's code is reused by import (the user's answer 3 of 2026-12-08: hmrec.ranking may import
hmrec.preranking) through views whose state root is stage 4's state, so nothing it writes goes
to a state of an earlier stage:

    prerank_view   a PrerankRun on stage 4's state whose "F" weeks are the F and the V weeks
                   (their R5 and R6 sources are the candidates' state's, as an F week's)
    chain_view     a FrozenRun on stage 4's state whose chain predicts V1-V4

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass, replace
from typing import Any

import yaml

from hmrec.config import BaseConfig, PreprocessConfig
from hmrec.data.folds import FoldManifest
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import RecallLock
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.prerank_lock import PrerankLock
from hmrec.preranking.search_plan import LgbConfig
from hmrec.ranking.columns import WideColumns
from hmrec.ranking.settings import RankingSettings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime


@dataclass(frozen=True)
class RankingRun:
    """One job or step of v2-s4-m0.

    Attributes:
        paths: The inputs (the local copy) and stage 4's state root: everything it writes.
        prerank_paths: The same inputs with stage 3's state root (read only).
        search_paths: The same inputs with the pre-ranker's state root (read only).
        stage3: Stage 3's context on its own state (read only): its settings, the table's
            columns, the recall lock, the candidates' and stage-2 paths.
        settings: configs/v2/ranking.yaml.
        columns: configs/v2/ranking_columns.yaml.
        prerank_lock: configs/v2/prerank.lock.yaml.
        base: configs/base.yaml with the v2 runtime.
        runtime: The v2 runtime of the job.
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the records).
    """

    paths: RecallDiagnosisPaths
    prerank_paths: RecallDiagnosisPaths
    search_paths: RecallDiagnosisPaths
    stage3: PrerankRun
    settings: RankingSettings
    columns: WideColumns
    prerank_lock: PrerankLock
    base: BaseConfig
    runtime: V2Runtime
    stamp: RunStamp
    run_id: str
    script: str

    @property
    def manifest(self) -> FoldManifest:
        """The fold manifest."""
        return self.stage3.manifest

    @property
    def preprocess(self) -> PreprocessConfig:
        """configs/preprocess.yaml."""
        return self.stage3.preprocess

    @property
    def lock(self) -> RecallLock:
        """configs/v2/recall.lock.yaml."""
        return self.stage3.lock


def prerank_view(run: RankingRun) -> PrerankRun:
    """Stage 3's context on stage 4's state (see the module docstring).

    Its F weeks are the F weeks and the V weeks: stage 3's code treats them all as F weeks
    (their R5 factors and R6 vectors are the candidates' state's; the R12 vectors and other
    sources a V week or the check's week computes are this state's). Its sample weeks are the
    check's week and the V weeks.
    """
    settings = run.settings
    weeks = (*settings.f_weeks, *settings.v_weeks)
    view = replace(
        run.stage3.settings, state=settings.state, d_weeks=(), f_weeks=weeks,
        sample_weeks=(settings.v_tables.check_week, *settings.prerank.sample_weeks),
        r12_chain_weeks=settings.chain.predicts,
    )  # fmt: skip
    return replace(run.stage3, paths=run.paths, settings=view, run_id=run.run_id,
                   script=run.script, stamp=run.stamp, runtime=run.runtime,
                   base=run.base)  # fmt: skip


def chain_view(run: RankingRun, paths: RecallDiagnosisPaths) -> FrozenRun:
    """Part C's context whose chain predicts V1-V4 from the update on F4 (on `paths`' state).

    Args:
        run: The run.
        paths: The state the chain's models are read from or written to: stage 4's for the V
            weeks, stage 3's (read only) for the model that predicts F4.
    """
    chain = run.settings.chain
    frozen = replace(run.stage3.frozen, weeks=chain.predicts,
                     first_update_week=chain.update_weeks[0], state=run.settings.state)  # fmt: skip
    return FrozenRun(
        paths=paths, stage2=run.stage3.stage2, base=run.base, runtime=run.runtime,
        preprocess=run.preprocess, settings=frozen, lock=run.lock, manifest=run.manifest,
        device=run.runtime.device, stamp=run.stamp, run_id=run.run_id, script=run.script,
    )  # fmt: skip


def state_of_week(run: RankingRun, week: str) -> RecallDiagnosisPaths:
    """The state of a week's pre-ranking table and samples: stage 3's (F) or stage 4's (V).

    Raises:
        ValueError: For a week that is neither an F nor a V week of m0.
    """
    if week in run.settings.f_weeks:
        return run.prerank_paths
    if week in run.settings.v_weeks:
        return run.paths
    raise ValueError(f"{week} is neither an F nor a V week of v2-s4-m0")


def read_lock_document(run: RankingRun) -> dict[str, Any]:
    """configs/v2/prerank.lock.yaml as written."""
    path = run.paths.project_root / run.settings.prerank_lock
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def locked_config(document: dict[str, Any]) -> LgbConfig:
    """The locked pre-ranker as a configuration of the search (read once, at its trees).

    Raises:
        ValueError: If the lock's arm is not LightGBM.
    """
    if document["arm"] != "lightgbm":
        raise ValueError(f"the lock's arm is {document['arm']}, not lightgbm")
    config = document["configuration"]
    trees = int(config["num_trees"])
    return LgbConfig(
        objective=str(config["objective"]), learning_rate=float(config["learning_rate"]),
        num_trees=trees, read_every=trees, num_leaves=int(config["num_leaves"]),
        min_data_in_leaf=int(config["min_data_in_leaf"]),
        negatives=int(document["sampling"]["negatives_per_positive"]),
        groups=tuple(str(group) for group in document["features"]["groups"]),
        depth=int(document["depth"]),
    )  # fmt: skip
