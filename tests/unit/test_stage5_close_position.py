"""Tests of hmrec.stage5_close.position and of the settings (v2-s5-m4).

The leaderboard is the one v1 recorded: 0.03792, 0.03741, 0.03623, 0.03563, of 2,954 teams. By
hand: 0.03714 has two recorded scores above it (0.03792, 0.03741), so its position is 3; 0.03600 has
three (v1's position 4, docs/v1/decisions.md, 2026-11-19); 0.04 has none, position 1; 0.03563, the
last recorded score, has three above it (every unrecorded score is at most 0.03563), position 4;
anything below 0.03563 cannot be placed from four recorded scores.
"""

from pathlib import Path

import pytest

from hmrec.paths import get_paths
from hmrec.stage5_close.position import position_of, position_rows, private_scores
from hmrec.stage5_close.settings import (
    Leaderboard,
    load_close_settings,
    parse_close_settings,
    parse_leaderboard,
)

BOARD = Leaderboard(2954, (0.03792, 0.03741, 0.03623, 0.03563), "v1's record", "late", 0.036)


def test_a_score_is_placed_by_the_recorded_scores_above_it() -> None:
    assert position_of(0.03714, BOARD) == (3, (0.03792, 0.03741))
    assert position_of(0.03700, BOARD) == (3, (0.03792, 0.03741))
    assert position_of(0.036, BOARD) == (4, (0.03792, 0.03741, 0.03623))
    assert position_of(0.04, BOARD) == (1, ())
    # A tie is not above: 0.03741 itself stands at 2, behind 0.03792 only.
    assert position_of(0.03741, BOARD) == (2, (0.03792,))
    assert position_of(0.03563, BOARD) == (4, (0.03792, 0.03741, 0.03623))


@pytest.mark.parametrize("score", [0.03562, 0.03])
def test_a_score_below_the_last_recorded_one_is_refused(score: float) -> None:
    with pytest.raises(ValueError, match="more of the leaderboard"):
        position_of(score, BOARD)


def test_the_rows_place_v2s_two_scores_and_v1s_as_a_check() -> None:
    verdict = [
        {"pair": "blend_over_v1", "first": "blend", "second": "v1_recorded",
         "first_private": "0.03714", "second_private": "0.036"},
        {"pair": "blend_over_lightgbm", "first": "blend", "second": "lightgbm",
         "first_private": "0.03714", "second_private": "0.037"},
    ]  # fmt: skip
    scores = private_scores(verdict)
    assert scores == {"blend": 0.03714, "lightgbm": 0.037}
    rows = position_rows(scores, BOARD)
    assert [(row["submission"], row["position"]) for row in rows] == [
        ("blend", "3"), ("lightgbm", "3"), ("v1_recorded", "4")]  # fmt: skip
    assert rows[0]["recorded_scores_above"] == "0.03792 0.03741"
    assert {row["label"] for row in rows} == {"late"}


def test_a_verdict_table_without_the_pair_is_refused() -> None:
    with pytest.raises(ValueError, match="blend_over_lightgbm"):
        private_scores([{"pair": "blend_over_v1"}])


def test_the_leaderboard_must_fall_strictly() -> None:
    raw = {"teams": 10, "top_private": [0.03, 0.03], "source": "s", "label": "l",
           "v1_private": 0.02}  # fmt: skip
    with pytest.raises(ValueError, match="fall strictly"):
        parse_leaderboard(raw)


def test_the_committed_config_loads() -> None:
    settings = load_close_settings(get_paths().stage5_close_config_file)
    assert settings.leaderboard.top_private[:2] == (0.03792, 0.03741)
    assert settings.billing.rate_machine == "n1-standard-8"
    assert settings.billing.computed["accelerators"] == ("accelerator", "NVIDIA_TESLA_T4")
    assert settings.storage.stage6_starts_from == "states/s5m2-kaggle"


def test_a_computed_category_must_be_a_known_rule_and_source(tmp_path: Path) -> None:
    import yaml

    raw = yaml.safe_load(get_paths().stage5_close_config_file.read_text(encoding="utf-8"))
    raw["billing"]["computed"]["gpus"] = {"accelerator": "NVIDIA_TESLA_T4"}
    with pytest.raises(ValueError, match="gpus"):
        parse_close_settings(raw)
    raw["billing"]["computed"].pop("gpus")
    raw["billing"]["computed"]["accelerators"] = {"accelerator": "NVIDIA_L4"}
    with pytest.raises(ValueError, match="NVIDIA_L4"):
        parse_close_settings(raw)
