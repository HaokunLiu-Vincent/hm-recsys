"""The tick's view of stage 5's context, its weeks and chains (v2-s6-m1; docs/mlops_v2.md §4, §9.4).

The fold manifest is the repository's: the T4 tick sees it as it is, the K tick sees K added
after T4 (a view; the file is not changed). A tick's window is the four weeks before its week;
the state's first tick takes the bootstrap's checkpoints after T3 (they predict T4), and the K
tick updates the T4 tick's copies on T4. o7-decide reads committed folders, written here by stage
2-5's commit_folder (tick_v2_example.commit). In full-customer mode (v2-s6-m2) a shard is a week of
its own, put after the window's last week with the tick's anchor, label end and the phase "S".
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from ranking_fake import fake_ranking_run
from tick_v2_example import commit, state_paths

from hmrec.data.folds import Fold, load_fold_manifest
from hmrec.paths import get_paths
from hmrec.tick_v2.job import week_states
from hmrec.tick_v2.layout import DCN_MODEL_DIR, DCN_SCORES_DIR, SHARD_PHASE
from hmrec.tick_v2.settings import load_tick_settings
from hmrec.tick_v2.steps_plain import BLEND, LIGHTGBM, NO, STOP, YES, dcn_ready, decide
from hmrec.tick_v2.view import (
    TickView,
    TickWeek,
    chain_location,
    chain_plans,
    chain_week,
    is_full_shard,
    shard_view,
    tick_manifest,
    window_of,
    with_week_after,
)

SETTINGS = load_tick_settings(get_paths().tick_config_file)
MANIFEST = load_fold_manifest(get_paths().fold_manifest_file)


def tick(week: str, previous: str) -> TickWeek:
    """A made-up tick of the rehearsal state."""
    return TickWeek(week, SETTINGS.weeks[week].anchor, "v2-s6-m1", "w", "b", previous, {})


def test_the_t4_tick_sees_the_manifest_as_it_is() -> None:
    view = tick_manifest(SETTINGS, MANIFEST, "T4")
    assert view == MANIFEST
    assert window_of(view, "T4") == ("V4", "T1", "T2", "T3")


def test_the_k_tick_sees_k_after_t4() -> None:
    view = tick_manifest(SETTINGS, MANIFEST, "K")
    assert view.names[-2:] == ("T4", "K")
    assert view.get("K") == Fold("K", "K", date(2020, 9, 23), date(2020, 9, 29))
    assert window_of(view, "K") == ("T1", "T2", "T3", "T4")
    assert "K" not in MANIFEST.names


def test_a_week_must_follow_the_one_it_is_put_after() -> None:
    with pytest.raises(ValueError, match="does not follow"):
        with_week_after(MANIFEST, "T4", Fold("K", "K", date(2020, 9, 20), date(2020, 9, 26)))


def test_the_first_tick_takes_the_bootstrap_checkpoints_and_k_updates_on_t4() -> None:
    first = chain_plans(tick("T4", ""), ("V4", "T1", "T2", "T3"))
    assert first["r6"].start == "boot/chains/r6/T3/T3.pt"
    assert (first["r12"].start_predicts, first["r12"].update_weeks) == ("T4", ())
    closing = chain_plans(tick("K", "states/x-20200916-a1"), ("T1", "T2", "T3", "T4"))
    assert closing["r6"].start == "prev/chains/r6/T3/T3.pt"
    assert (closing["r12"].start_predicts, closing["r12"].update_weeks) == ("T4", ("T4",))


def test_the_training_weeks_are_read_from_the_bootstrap_or_the_closing_tick() -> None:
    assert week_states(SETTINGS, "T4") == {"V4": "boot", "T1": "boot", "T2": "boot", "T3": "boot"}
    assert week_states(SETTINGS, "K")["T4"] == "own"


def test_o7_decides_from_the_state(tmp_path: Path) -> None:
    def final_test_dir(name: str, week: str) -> Path:
        return tmp_path / "final_test" / name / week

    # A made-up view: decide reads only its paths' final_test_dir.
    view = cast(TickView, SimpleNamespace(paths=SimpleNamespace(final_test_dir=final_test_dir)))

    def committed(name: str) -> None:
        part = pl.DataFrame({"query_id": [1], "article_idx": [2]})
        commit(final_test_dir(name, "T4"), {"part-00000.parquet": part}, {"week": "T4"})

    assert decide(view, ("T4",)) == STOP
    committed("top12-lightgbm-alone")
    assert decide(view, ("T4",)) == LIGHTGBM
    committed(DCN_SCORES_DIR)
    assert decide(view, ("T4",)) == LIGHTGBM  # the blend's Top-12 is missing
    committed(f"top12-{BLEND}")
    assert decide(view, ("T4",)) == BLEND


def test_o4_ready_answers_from_the_committed_model_of_the_week(tmp_path: Path) -> None:
    work = state_paths(tmp_path, "s6m3-smoke-20200916-a1")
    assert dcn_ready(work, "T4") == NO
    # A training that was killed while it committed leaves a file and no record: no model.
    model = work.final_test_dir(DCN_MODEL_DIR, "T4")
    model.mkdir(parents=True)
    (model / "model.pt").write_bytes(b"half a model")
    assert dcn_ready(work, "T4") == NO
    commit(work.final_test_dir(DCN_MODEL_DIR, "K"), {"model.pt": b"c"}, {"week": "K"})
    assert dcn_ready(work, "T4") == NO  # another week's model
    assert dcn_ready(work, "K") == YES


def k_view(tmp_path: Path, previous: str = "states/x-20200916-a1") -> TickView:
    """The K tick's view: stage 4's real context (ranking_fake.py) with K's manifest.

    Only the fields shard_view and the chains' functions read are set: the manifest (through
    stage 3's context), the window and the chains' plans.
    """
    week = tick("K", previous)
    manifest = tick_manifest(SETTINGS, MANIFEST, "K")
    window = window_of(manifest, "K")
    ranking = fake_ranking_run(tmp_path)
    m0 = replace(ranking, stage3=replace(ranking.stage3, manifest=manifest))
    settings = SimpleNamespace(windows={"K": window}, chains=chain_plans(week, window))
    view = TickView(
        paths=ranking.paths, m0=m0, settings=cast(Any, settings), evaluation=cast(Any, None),
        search=cast(Any, None), phase_b=cast(Any, None), lock={}, rule=cast(Any, None),
        prices=cast(Any, None), tick=week,
    )  # fmt: skip
    return view


def test_a_shard_is_a_week_of_its_own_after_the_window(tmp_path: Path) -> None:
    view = k_view(tmp_path)
    shard = shard_view(view, "S01", SHARD_PHASE)
    assert shard.manifest.names[-2:] == ("T4", "S01") and "K" not in shard.manifest.names
    # The shard has the tick's anchor and label end, and the phase no label door knows.
    assert shard.manifest.get("S01") == Fold("S01", "S", date(2020, 9, 23), date(2020, 9, 29))
    assert is_full_shard(shard, "S01") and not is_full_shard(shard, "T4")
    assert not is_full_shard(view, "S01")  # not in the tick's own view
    assert view.manifest.names[-1] == "K"  # the tick's view is not changed
    # A week of the view (buyers mode's shard, the check's T4) is the view itself.
    assert shard_view(view, "K", SHARD_PHASE) is view
    assert shard_view(view, "T4", SHARD_PHASE) is view


def test_the_checkpoint_that_predicts_the_ticks_week(tmp_path: Path) -> None:
    closing = k_view(tmp_path)  # it updates the chains on the closed week T4
    assert [chain_week(closing, chain) for chain in ("r6", "r12")] == ["T4", "T4"]
    assert chain_location(closing, "r6") == "own/chains/r6/T4/T4.pt"
    first = k_view(tmp_path / "first", previous="")  # the state's first tick updates nothing
    assert chain_week(first, "r12") == "T4"  # the window's last week: the bootstrap's copy
    assert chain_location(first, "r12") == "own/chains/r12/T4/T4.pt"
