"""The report's text and its placeholders (hmrec.report_v2.text; v2-s7-m2)."""

from dataclasses import replace

import pytest

from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import FigureSpec, Source
from hmrec.report_v2.text import (
    HEAD,
    ReportParts,
    fill,
    numbers_in,
    places_of_numbers,
    sections,
    typed_numbers,
    write_report,
)

NUMBERS = {
    "map_blend": Number("map_blend", "0.041464", 0.0414642, "map", "the blend", ("results/a.csv",),
                        "value where name=blend"),
    "gain": Number("gain", "+5.88%", 0.0587612, "change", "the gain",
                   ("results/a.csv", "configs/lock.yaml"), "= map_blend / map_v1 - 1"),
    "usd": Number("usd", "3.64", 3.6394, "usd", "a cost", ("results/cost.csv",), "usd"),
}  # fmt: skip
SOURCES = {
    "scores": Source("results/a.csv", "the scores"),
    "lock": Source("configs/lock.yaml", "the settings"),
    "cost": Source("results/cost.csv", "the cost"),
}
WEEKS = FigureSpec("weeks", "v2 is {{gain}} ahead", "One seed.", "By week.",
                   "Bars [by week]: {{gain}}.")  # fmt: skip
COST = FigureSpec("cost", "It is cheap", "A run costs {{usd}} USD.", "By stage.", "Bars by stage.")
PARTS = ReportParts(NUMBERS, (WEEKS, COST), SOURCES, {"weeks": ["map_blend"]})
SOURCE_TEXT = """# A report

It costs {{usd}} USD.

## 1. Summary

- v2 scores {{map_blend}},
  see {{see:cost}}.

{{figure:weeks}}

| what | value |
|---|---|
| gain | {{gain}} |

## Notes

{{figure:cost}}
"""


# ---------------------------------------------------------------- numbers typed by hand


@pytest.mark.parametrize(
    ("text", "typed"),
    [
        ("v2 scores 0.041464 on the test weeks", ["0.041464"]),
        ("the gain is +5.88%.", ["+5.88%."]),
        ("in all four weeks", ["four"]),
        ("Twelve channels, a dozen of them", ["Twelve", "dozen"]),
        ("hundreds of runs", ["hundreds"]),
        ("the best 12 articles", ["12"]),
        ("the weeks T1 to T5", ["T5"]),  # there is no fifth test week
        ("DCNv3 and v3", ["DCNv3", "v3"]),
        ("| 1,500 |", ["1,500"]),
    ],
)
def test_a_number_typed_by_hand_is_found(text: str, typed: list[str]) -> None:
    assert typed_numbers(text) == typed


@pytest.mark.parametrize(
    "text",
    [
        "MAP@12 of v1 and v2, a Top-12 by DCNv2 and GRU4Rec, and Recall@300",
        "the weeks D1 to D4 and the channels R1, R11 and R12",
        "two rankers and three seeds, one of them",
        "`m2-depth800-A` in [the record](milestone_results_v2.md#5-stage-3-pre-ranking)",
        "section 7, sections 2, 3 and 11, and §5.26 of v2-s7-m2",
        "## 11. Where every number comes from",
        "{{recall_r6_last}} of {{k_last}}, {{see:test_weeks}}",
        "<!-- 12 lines\n of a note -->",
        "points per hundred candidates",
        "points per\n  hundred candidates",  # the line may end inside the unit
    ],
)
def test_a_name_with_a_digit_is_no_number(text: str) -> None:
    assert typed_numbers(text) == []


# ---------------------------------------------------------------- where a number is shown


def test_the_numbers_of_a_text_each_once() -> None:
    assert numbers_in("{{usd}} {{gain}} {{usd}} {{see:weeks}} {{sources}}") == ("usd", "gain")


def test_a_part_is_named_by_its_heading() -> None:
    assert [name for name, _ in sections(SOURCE_TEXT)] == [HEAD, "section 1", "Notes"]


def test_where_each_number_is_shown() -> None:
    # `gain` stands in the table of section 1 and in the title of figure 1, which was drawn from
    # `map_blend` without naming it; `usd` stands in the note of figure 2.
    assert places_of_numbers(SOURCE_TEXT, PARTS) == {
        "usd": [HEAD, "figure 2"],
        "map_blend": ["section 1", "figure 1"],
        "gain": ["section 1", "figure 1"],
    }


# ---------------------------------------------------------------- the report


def test_an_unknown_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="not declared.*lost"):
        fill("{{lost}}", NUMBERS)
    with pytest.raises(ValueError, match="figures that are not declared.*lost"):
        write_report("{{see:lost}}", PARTS)
    with pytest.raises(ValueError, match="nothing fills"):
        write_report("{{Map-Blend}}", PARTS)


def test_the_report_holds_every_number_in_its_place() -> None:
    report = write_report(SOURCE_TEXT, PARTS)
    assert "It costs 3.64 USD." in report
    assert "- v2 scores 0.041464,\n  see Figure 2." in report
    assert "| gain | +5.88% |" in report
    # A figure is a picture with its caption; brackets would end the alternative text early.
    assert "![Bars (by week): +5.88%.](figures/weeks.png)\n\n**Figure 1.** By week." in report
    assert "![Bars by stage.](figures/cost.png)\n\n**Figure 2.** By stage." in report
    assert "One seed." not in report  # the note is in the picture
    assert "{{" not in report


def test_the_table_of_the_sources_says_where_their_numbers_are_shown() -> None:
    report = write_report(SOURCE_TEXT + "\n{{sources}}\n", PARTS)
    assert "| `results/a.csv` | the scores | 2 | section 1, figure 1 |" in report
    assert "| `configs/lock.yaml` | the settings | 1 | section 1, figure 1 |" in report
    # In the report's own order: what stands above section 1 comes first.
    assert f"| `results/cost.csv` | the cost | 1 | {HEAD}, figure 2 |" in report


def test_the_table_of_the_forms_has_a_row_for_every_kind_that_is_shown() -> None:
    report = write_report("- {{usd}}\n\n{{forms}}\n", replace(PARTS, figures=()))
    assert "| a cost of a stage, a run or a bill | USD, two decimals | 3.64 |" in report
    assert "MAP@12" not in report  # declared, but this text does not show it
