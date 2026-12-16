"""The readings and the predictions of v2-s5-m3 (hmrec.depth_followup.readings; §5.16).

Hand-computed: d = measured / control - 1; a week is higher when strictly above. The readings are
the config's (helps: d >= +1% and at least 3 weeks higher; hurts: d <= -1%; otherwise no
detectable effect, the case d >= +1% with fewer than 3 weeks named so).
"""

import pytest

from hmrec.depth_followup.readings import (
    ABOVE,
    BELOW,
    INSIDE,
    Comparison,
    mean,
    place,
    read_effect,
    readings_rows,
)
from hmrec.depth_followup.settings import Readings

READINGS = Readings(
    helps_at_least=0.01, weeks_higher_at_least=3, hurts_at_most=-0.01,
    noise_yardstick=0.004811935,
    texts={"helps": "depth 1,500 helps", "hurts": "depth 1,500 hurts",
           "otherwise": "no detectable effect"},
)  # fmt: skip
CONTROL_WEEKS = {"V1": 0.030, "V2": 0.032, "V3": 0.036, "V4": 0.037}


def comparison(measured: float, weeks: dict[str, float]) -> Comparison:
    return Comparison(measured, 0.034, weeks, CONTROL_WEEKS)


def test_helps_needs_one_percent_and_three_weeks() -> None:
    # 0.0345 / 0.034 - 1 = +1.47%; V1, V2, V3 higher, V4 lower: 3 weeks.
    found = comparison(0.0345, {"V1": 0.031, "V2": 0.033, "V3": 0.037, "V4": 0.036})
    assert found.difference == pytest.approx(0.0147059, rel=1e-5)
    assert found.weeks_higher == 3
    assert read_effect(READINGS, found) == "depth 1,500 helps"


def test_one_percent_in_two_weeks_is_named_no_detectable_effect() -> None:
    # +1.47%, but only V1 and V2 higher (V3 equal is not higher).
    found = comparison(0.0345, {"V1": 0.031, "V2": 0.033, "V3": 0.036, "V4": 0.036})
    assert found.weeks_higher == 2
    assert read_effect(READINGS, found) == (
        "no detectable effect (d >= +1%, but higher in fewer than 3 weeks)"
    )


def test_hurts_and_no_detectable_effect() -> None:
    # 0.0336 / 0.034 - 1 = -1.18%: hurts, whatever the weeks.
    lower = comparison(0.0336, {"V1": 0.031, "V2": 0.033, "V3": 0.037, "V4": 0.038})
    assert read_effect(READINGS, lower) == "depth 1,500 hurts"
    # 0.0342 / 0.034 - 1 = +0.59%: inside (-1%, +1%).
    small = comparison(0.0342, CONTROL_WEEKS)
    assert small.weeks_higher == 0
    assert read_effect(READINGS, small) == "no detectable effect"


def test_a_prediction_is_inside_below_or_above_its_range() -> None:
    assert place(-0.004, (-0.005, 0.005)) == INSIDE
    assert place(0.005, (-0.005, 0.005)) == INSIDE
    assert place(-0.0051, (-0.005, 0.005)) == BELOW
    assert place(0.02, (0.0, 0.01)) == ABOVE
    assert mean([1.0, 2.0, 4.0]) == pytest.approx(7 / 3)
    with pytest.raises(ValueError):
        mean([])


def test_the_rows_hold_the_reading_and_the_two_predictions() -> None:
    comparisons = {
        "all": comparison(0.0342, CONTROL_WEEKS),
        # The new-article slice: 0.0285 / 0.0278 - 1 = +2.52%.
        "new_article": Comparison(0.0285, 0.0278, CONTROL_WEEKS, CONTROL_WEEKS),
    }
    predictions = {"V_pooled": (-0.005, 0.005), "V_new_article": (0.01, 0.03)}
    rows = readings_rows(READINGS, predictions, "V", comparisons)
    assert [(row["kind"], row["name"], row["verdict"]) for row in rows] == [
        ("reading", "depth 1,500 on V1-V4", "no detectable effect"),
        # 0.0342 / 0.034 - 1 = +0.588%, above the range [-0.5%, +0.5%].
        ("prediction", "V_pooled", ABOVE),
        ("prediction", "V_new_article", INSIDE),
    ]
    assert rows[0]["noise_yardstick"] == repr(0.004811935)
    assert float(rows[2]["difference"]) == pytest.approx(0.0285 / 0.0278 - 1)
