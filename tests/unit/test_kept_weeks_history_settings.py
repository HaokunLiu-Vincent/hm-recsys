"""The weeks and folders of the score sources' history (v2-s6-m3, part D)."""

import copy
from dataclasses import replace
from typing import Any

import pytest
from tick_v2_example import MANIFEST, PROJECT

from hmrec.kept_weeks.history_settings import HistorySettings, load_history_settings
from hmrec.tick_v2.score_sources import read_definitions

COMMITTED = read_definitions(PROJECT)


def loaded(**changes: Any) -> HistorySettings:
    """The committed history with changed fields ("psi_weeks", "strength", "reference_week")."""
    raw = copy.deepcopy(dict(COMMITTED.raw))
    for name, value in changes.items():
        if name == "strength":
            raw["strength"]["weeks"] = value
        elif name == "reference_week":
            raw["psi"]["reference_week"] = value
        else:
            raw["history"][name] = value
    return load_history_settings(replace(COMMITTED, raw=raw), MANIFEST, "T4")


def test_the_committed_history_ends_before_the_pipelines_first_week() -> None:
    settings = loaded()
    assert settings.weeks[0] == "D1" and settings.weeks[-1] == "T3" and len(settings.weeks) == 15
    # The PSI's ten weeks and the week before the first of them; the D weeks have no table.
    assert settings.table_weeks == ("F1", "F2", "F3", "F4", "V1", "V2", "V3", "V4", "T1", "T2",
                                    "T3")  # fmt: skip
    assert (settings.before("F1"), settings.before("T1")) == ("D4", "V4")
    # Every signal of the update has at least the user's 8 weeks: D2-T3 are 14.
    assert len(settings.weeks[1:]) == 14 and len(settings.psi_weeks) == 10


def test_every_week_is_read_where_its_state_keeps_it() -> None:
    settings = loaded()
    assert settings.vectors_folder("r12", "D3") == "states/s2m0-recall/search/D3/r12_vectors"
    assert settings.vectors_folder("r12", "V2") == "states/s4m0-ranking/prerank/V2/r12_vectors"
    assert settings.vectors_folder("r5", "T1") == "states/s5m0-test/search/T1/r5_factors"
    assert settings.table_folder("F4") == "states/s3m0-prerank/prerank/F4/table"
    assert settings.model_folder("lightgbm", "V1") == "states/s4m1-lgb/ranking_search/S2-f1/V1"
    checkpoints = settings.r6_checkpoints()
    # The update trained on D4 predicts F1, the one trained on T2 predicts T3.
    assert checkpoints["D4"] == "states/s2m3-candidates/chains/r6/D4"
    assert checkpoints["T2"] == "states/s5m0-test/chains/r6/T2" and len(checkpoints) == 11


def test_a_history_that_breaks_a_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="do not follow one another"):
        loaded(weeks=["D2", "D4"])
    judged = [*COMMITTED.raw["history"]["weeks"], "T4"]
    with pytest.raises(ValueError, match="not before T4"):
        loaded(weeks=judged)
    # No label of a T week is read to make a history (the user's decision 6).
    with pytest.raises(ValueError, match="F and V weeks only"):
        loaded(strength=["V4", "T1"])
    with pytest.raises(ValueError, match="has no table"):
        loaded(reference_week="D3")
    with pytest.raises(ValueError, match="no folder of F1"):
        loaded(tables={"V": "states/x/{week}", "T": "states/x/{week}"})
    with pytest.raises(ValueError, match="R6's checkpoints cover"):
        loaded(losses={"r6_checkpoints": {"states/x/{week}": ["D4"]}})
