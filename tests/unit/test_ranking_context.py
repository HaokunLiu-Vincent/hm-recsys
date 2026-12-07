"""The views of hmrec.ranking.context: stage 3's code on stage 4's state (v2-s4-m0).

prerank_view treats the V weeks and the check's week as F weeks (their R5 factors and R6
vectors are the candidates' state's) and writes into stage 4's state; chain_view's chain
updates on F4, V1, V2 and V3, so its models predict V1-V4; the locked configuration is the
lock's (run A at 50 trees, depth 800, 40 negatives) and its columns are the lock's.
"""

from pathlib import Path

import pytest
from ranking_fake import fake_ranking_run

from hmrec.paths import get_paths
from hmrec.preranking.search_plan import LgbConfig
from hmrec.ranking.context import (
    chain_view,
    locked_config,
    prerank_view,
    read_lock_document,
    state_of_week,
)
from hmrec.ranking.settings import load_ranking_settings
from hmrec.ranking.steps import week_of_part, week_steps


def test_the_prerank_view_treats_the_v_weeks_as_f_weeks(tmp_path: Path) -> None:
    run = fake_ranking_run(tmp_path)
    view = prerank_view(run)
    assert view.paths.state_root == run.paths.state_root
    assert view.candidates.state_root.name == "s2m3-candidates"
    # Every panel week is an F week to stage 3's code (the wide table reads F1-F3's sources).
    assert not any(view.settings.is_d_week(week) for week in run.settings.panel_weeks)
    with pytest.raises(ValueError, match="not D1"):
        view.settings.is_d_week("D1")
    assert view.settings.r12_chain_weeks == ("V1", "V2", "V3", "V4")
    assert state_of_week(run, "F2") == run.prerank_paths
    assert state_of_week(run, "V3") == run.paths
    with pytest.raises(ValueError, match="neither"):
        state_of_week(run, "T1")


def test_the_chain_updates_on_f4_to_v3(tmp_path: Path) -> None:
    run = fake_ranking_run(tmp_path)
    view = chain_view(run, run.paths)
    assert view.settings.update_weeks(view.manifest) == ("F4", "V1", "V2", "V3")
    assert chain_view(run, run.prerank_paths).paths.state_root.name == "s3m0-prerank"


def test_the_locked_configuration_is_the_locks(tmp_path: Path) -> None:
    run = fake_ranking_run(tmp_path)
    config = locked_config(read_lock_document(run))
    assert config == LgbConfig("lambdarank", 0.1, 50, 50, 63, 500, 40,
                               ("base", "g1", "g2", "g3", "g4"), 800)  # fmt: skip
    assert run.stage3.columns.of_groups(config.groups) == run.prerank_lock.columns


def test_the_steps_of_a_week_job() -> None:
    settings = load_ranking_settings(get_paths().ranking_config_file)
    assert week_steps(settings, "V2")[-1] == "samples"
    assert week_steps(settings, "F4")[-1] == "check"
    with pytest.raises(ValueError, match="V week"):
        week_steps(settings, "F1")
    assert week_of_part("week-V1") == "V1" and week_of_part("check-F4") == "F4"
    with pytest.raises(ValueError, match="part"):
        week_of_part("wide-F1")
