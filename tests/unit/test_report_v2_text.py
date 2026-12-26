"""The report's text and its placeholders (hmrec.report_v2.text; v2-s7-m2)."""

from dataclasses import replace

import pytest

from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import FigureSpec, Source
from hmrec.report_v2.text import (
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
DRAWN = FigureSpec("weeks", "v2 is {{gain}} ahead", "By week.", "Bars [by week]: {{gain}}.",
                   "Bars.", True)  # fmt: skip
PLANNED = FigureSpec("cost", "It is cheap", "By stage.", "Bars by stage.", "Bars.", False,
                     ("cost",))  # fmt: skip
PARTS = ReportParts(NUMBERS, (DRAWN, PLANNED), SOURCES, {"weeks": ["map_blend"]}, outline=False)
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
    ],
)
def test_a_name_with_a_digit_is_no_number(text: str) -> None:
    assert typed_numbers(text) == []


# ---------------------------------------------------------------- where a number is shown


def test_the_numbers_of_a_text_each_once() -> None:
    assert numbers_in("{{usd}} {{gain}} {{usd}} {{see:weeks}} {{sources}}") == ("usd", "gain")


def test_a_part_is_named_by_its_heading() -> None:
    assert [name for name, _ in sections(SOURCE_TEXT)] == ["head", "section 1", "Notes"]


def test_where_each_number_is_shown() -> None:
    # `gain` stands in the table of section 1 and in the figure's title; the figure was drawn
    # from `map_blend`, which its words do not name.
    assert places_of_numbers(SOURCE_TEXT, PARTS) == {
        "usd": ["head"],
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
    # A drawn figure is a picture with its caption; brackets would end the alternative text early.
    assert "![Bars (by week): +5.88%.](figures/weeks.png)\n\n**Figure 1.** By week." in report
    assert "> **Figure 2, to be drawn: It is cheap**" in report
    assert "<sub>`cost.csv`</sub>" in report  # the table it will be drawn from
    assert "{{" not in report


def test_an_outline_names_the_files_of_every_claim() -> None:
    report = write_report(SOURCE_TEXT, replace(PARTS, outline=True))
    assert "- v2 scores 0.041464,\n  see Figure 2.\\\n  <sub>`a.csv`</sub>\n" in report
    assert "| gain | +5.88% |\n\n<sub>`a.csv`, `configs/lock.yaml`</sub>\n" in report
    assert "It costs 3.64 USD.\n\n## 1." in report  # a sentence outside a bullet gets no line


def test_the_table_of_the_sources_says_where_their_numbers_are_shown() -> None:
    report = write_report(SOURCE_TEXT + "\n{{sources}}\n", PARTS)
    assert "| `results/a.csv` | the scores | 2 | section 1, figure 1 |" in report
    assert "| `configs/lock.yaml` | the settings | 1 | section 1, figure 1 |" in report
    # The planned figure counts for its table although it was not drawn from it yet.
    assert "| `results/cost.csv` | the cost | 1 | figure 2, head |" in report


def test_the_table_of_the_forms_has_a_row_for_every_kind_that_is_shown() -> None:
    report = write_report("- {{usd}}\n\n{{forms}}\n", replace(PARTS, figures=()))
    assert "| a cost of a stage, a run or a bill | USD, two decimals | 3.64 |" in report
    assert "MAP@12" not in report  # declared, but this text does not show it


def test_the_list_of_the_figures_says_which_are_drawn() -> None:
    report = write_report("{{figures}}\n", PARTS)
    assert "| 1 | v2 is +5.88% ahead | Bars. | `a.csv` | drawn: `figures/weeks.png` |" in report
    assert "| 2 | It is cheap | Bars. | `cost.csv` | planned |" in report
