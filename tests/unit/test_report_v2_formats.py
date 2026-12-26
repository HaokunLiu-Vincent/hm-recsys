"""One form for one kind of number (hmrec.report_v2.formats; v2-s7-m2)."""

import pytest

from hmrec.report_v2.formats import KINDS, MINUS, TEXT_KINDS, shown


@pytest.mark.parametrize(
    ("value", "kind", "text"),
    [
        (0.0414642, "map", "0.041464"),
        (0.03714, "kaggle", "0.03714"),
        (0.0587612, "change", "+5.88%"),
        (-0.0100951, "change", f"{MINUS}1.01%"),
        (0.0, "change", "+0.00%"),
        (0.0048119, "spread", "0.48%"),
        (0.5702411, "recall", "57.02%"),
        (0.12961, "points", "+12.96 points"),
        (-0.00251, "points", f"{MINUS}0.25 points"),
        (0.01, "percent", "1%"),
        (0.015, "percent", "1.5%"),
        (0.7852, "share", "78.5%"),
        (1371980, "count", "1,371,980"),
        (12, "word", "twelve"),
        (783.6, "per_customer", "784"),
        (1492.6, "per_customer", "1,493"),
        (2.2593, "times", "2.26"),
        (1086.234, "usd", "1,086.23"),
        (0.064894, "usd_unit", "0.065"),
        (707.08, "gib", "707.1"),
        (27.44, "hours", "27.4"),
        (42.18, "seconds", "42.2"),
        (7.13, "minutes", "7.1"),
        (0.5, "setting", "0.5"),
        ("2020-08-26", "day", "26 Aug 2020"),
        ("2020-09-02T03:04:05", "day", "2 Sep 2020"),
        ("run A", "text", "run A"),
    ],
)
def test_each_kind_has_one_form(value: float | str, kind: str, text: str) -> None:
    assert shown(value, kind) == text


def test_a_tie_is_rounded_as_a_reader_rounds_it() -> None:
    # The float nearest to 0.245 lies below it, and Python's format would write 0.24.
    assert f"{0.245:.2f}" == "0.24"
    assert shown(0.245, "usd") == "0.25"
    assert shown(1129.25, "hours") == "1129.3"
    assert shown(-0.00125, "change") == f"{MINUS}0.13%"  # -0.125%, away from zero


def test_a_duration_is_minutes_under_an_hour_and_hours_above() -> None:
    assert shown(421, "duration") == "7 min"  # 7.02 minutes
    assert shown(7746, "duration") == "2 h 9 min"  # 129.1 minutes
    assert shown(3599, "duration") == "1 h 0 min"  # 59.98 minutes are 60


@pytest.mark.parametrize("value", [2.5, 21, -1])
def test_a_word_is_a_whole_number_up_to_twenty(value: float) -> None:
    with pytest.raises(ValueError, match="not a whole number from 0 to 20"):
        shown(value, "word")


def test_a_count_is_whole() -> None:
    with pytest.raises(ValueError, match="not a whole number"):
        shown(3.4, "count")


def test_a_value_that_does_not_fit_its_kind_is_refused() -> None:
    for value, kind in (("0.041", "map"), (0.041, "day"), (0.041, "unknown")):
        with pytest.raises(ValueError, match="does not fit the kind"):
            shown(value, kind)


def test_every_kind_says_what_it_is_and_how_it_looks() -> None:
    assert all(kind.what and kind.form for kind in KINDS.values())
    assert not set(KINDS) & set(TEXT_KINDS)
