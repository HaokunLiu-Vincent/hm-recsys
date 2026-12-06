"""hmrec.preranking.search_settings: configs/v2/preranking_search.yaml reads and is checked."""

from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.preranking.search_settings import RateCurve, check_settings, load_search_settings

REPO = Path(__file__).resolve().parents[2]
WEEKS = ("D1", "D2", "D3", "D4", "F1", "F2", "F3", "F4")


def test_the_committed_search_reads() -> None:
    settings = load_search_settings(REPO / "configs" / "v2" / "preranking_search.yaml", WEEKS)
    assert settings.targets["F1"] == ("D1", "D2", "D3", "D4")
    assert settings.targets["F4"] == ("D4", "F1", "F2", "F3")
    assert [c.rate for c in settings.lightgbm.stages.rates] == [0.1, 0.2, 0.05]
    # Equal steps of learning rate x trees: 0.05 x 100 = 0.1 x 50 = 0.2 x 25.
    assert {c.rate * c.read_every for c in settings.lightgbm.stages.rates} == {5.0}
    assert settings.lightgbm.fixed["data_random_seed"] == 42
    assert settings.cold_mlp.seeds == (42, 43, 44) and settings.cold_mlp.final_epochs == 8
    assert settings.measure.depth == 1500 and settings.measure.k == 300
    assert settings.cap_usd == 27.0


def test_a_target_must_train_on_four_earlier_sample_weeks() -> None:
    settings = load_search_settings(REPO / "configs" / "v2" / "preranking_search.yaml", WEEKS)
    wrong = replace(settings, targets={"F1": ("D1", "D2", "D3", "F1")})
    with pytest.raises(ValueError, match="four sample weeks"):
        check_settings(wrong, WEEKS)
    stages = replace(settings.lightgbm.stages, rates=(RateCurve(0.1, 600, 70),))
    with pytest.raises(ValueError, match="does not divide"):
        check_settings(replace(settings, lightgbm=replace(settings.lightgbm, stages=stages)), WEEKS)
