"""A RankingRun of v2-s4-m0 on temporary state roots, with the committed configs (not a test).

The states sit in tmp_path/bucket/states/ so that other_state_root finds them; nothing is
written there unless a test writes it. The runtime and the commit are stand-ins.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

from hmrec.config import load_base_config, load_preprocess_config
from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    get_paths,
    recall_diagnosis_paths,
)
from hmrec.preranking.columns import load_table_columns
from hmrec.preranking.context import PrerankRun, other_paths
from hmrec.preranking.prerank_lock import load_prerank_lock
from hmrec.preranking.settings import load_prerank_settings
from hmrec.ranking.columns import load_wide_columns
from hmrec.ranking.context import RankingRun
from hmrec.ranking.settings import load_ranking_settings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime

PROJECT = get_paths()


def fake_ranking_run(tmp_path: Path) -> RankingRun:
    """The run on tmp_path/bucket/states/s4m0-ranking (see the module docstring)."""
    settings = load_ranking_settings(PROJECT.ranking_config_file)
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(tmp_path / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(tmp_path / "bucket" / settings.state),
    }
    paths = recall_diagnosis_paths(PROJECT, environment)
    runtime = cast(V2Runtime, SimpleNamespace(
        machine_type=settings.machine, device="cpu", num_threads=2,
        columns=lambda: {"num_threads": "2"}, device_columns=lambda: {"device": "cpu"},
    ))  # fmt: skip
    base = load_base_config(PROJECT.base_config_file)
    stamp = RunStamp(git_commit="c" * 40, git_dirty=False)
    prerank_settings = load_prerank_settings(PROJECT.preranking_config_file)
    stage3 = PrerankRun(
        paths=other_paths(paths, settings.prerank_state),
        candidates=other_paths(paths, settings.candidates_state),
        stage2=other_paths(paths, settings.stage2_state), base=base, runtime=runtime,
        preprocess=load_preprocess_config(PROJECT.preprocess_config_file),
        settings=prerank_settings, columns=load_table_columns(PROJECT.preranking_columns_file),
        lock=load_recall_lock(PROJECT.recall_lock_file),
        frozen=load_frozen_settings(PROJECT.frozen_candidates_config_file),
        manifest=load_fold_manifest(PROJECT.fold_manifest_file), stamp=stamp,
        run_id="test-run", script="test",
    )  # fmt: skip
    lock = load_prerank_lock(PROJECT.prerank_lock_file)
    assert lock is not None
    return RankingRun(
        paths=paths, prerank_paths=other_paths(paths, settings.prerank_state),
        search_paths=other_paths(paths, settings.search_state), stage3=stage3,
        settings=settings, columns=load_wide_columns(PROJECT.ranking_columns_file),
        prerank_lock=lock, base=base, runtime=runtime, stamp=stamp, run_id="test-run",
        script="test",
    )  # fmt: skip
