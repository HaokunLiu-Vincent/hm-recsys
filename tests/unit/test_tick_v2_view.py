"""The tick's view of stage 5's context, its weeks and chains (v2-s6-m1; docs/mlops_v2.md §4, §9.4).

The fold manifest is the repository's: the T4 tick sees it as it is, the K tick sees K added
after T4 (a view; the file is not changed). A tick's window is the four weeks before its week;
the state's first tick takes the bootstrap's checkpoints after T3 (they predict T4), and the K
tick updates the T4 tick's copies on T4.
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from hmrec.data.folds import Fold, load_fold_manifest
from hmrec.paths import get_paths
from hmrec.tick_v2.job import week_states
from hmrec.tick_v2.layout import DCN_MODEL_DIR, DCN_SCORES_DIR
from hmrec.tick_v2.settings import load_tick_settings
from hmrec.tick_v2.steps_plain import BLEND, LIGHTGBM, STOP, decide
from hmrec.tick_v2.view import (
    TickView,
    TickWeek,
    chain_plans,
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

    def commit(name: str) -> None:
        folder = final_test_dir(name, "T4")
        folder.parent.mkdir(parents=True, exist_ok=True)
        (folder.parent / "T4.json").write_text("{}", encoding="utf-8")

    assert decide(view, ("T4",)) == STOP
    commit("top12-lightgbm-alone")
    assert decide(view, ("T4",)) == LIGHTGBM
    commit(DCN_SCORES_DIR)
    commit(f"top12-{BLEND}")
    assert decide(view, ("T4",)) == BLEND
    assert DCN_MODEL_DIR == "dcn_model"
