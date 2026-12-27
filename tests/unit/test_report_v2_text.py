"""A text with numbers and its placeholders (hmrec.report_v2.text; v2-s7-m2, m3)."""

import pytest

from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import FigureSpec, NumberSpec, Source, TextSpec
from hmrec.report_v2.text import (
    HEAD,
    TextParts,
    described_files,
    figures_in,
    fill,
    numbers_in,
    places_of_numbers,
    sections,
    typed_numbers,
    write_text,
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
SPECS = (NumberSpec("map_blend", "the blend", "map", source="scores"),
         NumberSpec("gain", "the gain", "change", formula="map_blend / 0.0391 - 1"),
         NumberSpec("usd", "a cost", "usd", source="cost"))  # fmt: skip
PARTS = TextParts(NUMBERS, SPECS, {"weeks": WEEKS, "cost": COST}, SOURCES,
                  {"weeks": ["map_blend"]})  # fmt: skip
REPORT = TextSpec("report", "docs/v2/report.source.md", "docs/v2/report.md")
README = TextSpec("readme", "docs/readme.source.md", "README.md")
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
        "Copyright (c) 2026 the author",
        "points per hundred candidates",
        "points per\n  hundred candidates",  # the line may end inside the unit
        "```bash\nuv python install 3.12\n```",
        "{{describes: src/hmrec/recall/r1_popularity.py,\n  configs/m8_final.yaml}}",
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


def test_a_text_numbers_its_figures_itself() -> None:
    other = "{{figure:cost}}\n\nAs {{see:weeks}} shows.\n\n{{figure:weeks}}\n"
    assert figures_in(other) == ("cost", "weeks")
    assert places_of_numbers(other, PARTS)["usd"] == ["figure 1"]
    written = write_text(other, REPORT, PARTS)
    assert "**Figure 1.** By stage." in written
    assert "As Figure 2 shows." in written


# ---------------------------------------------------------------- the files a section describes

DESIGN = """## 1. Recall

{{describes: src/hmrec/recall/, configs/v2/recall.lock.yaml,
  configs/ranker.yaml, infra/operate.sh}}

## 2. Ranking
"""


def test_a_section_names_the_files_it_describes() -> None:
    paths = ("src/hmrec/recall/", "configs/v2/recall.lock.yaml", "configs/ranker.yaml",
             "infra/operate.sh")  # fmt: skip
    assert described_files(DESIGN) == {HEAD: (), "section 1": paths, "section 2": ()}
    written = write_text(DESIGN, REPORT, PARTS)
    assert (
        "| Code that this section describes | Configs | Locks |\n"
        "|---|---|---|\n"
        "| [`src/hmrec/recall/`](../../src/hmrec/recall/), "
        "[`infra/operate.sh`](../../infra/operate.sh) "
        "| [`configs/ranker.yaml`](../../configs/ranker.yaml) "
        "| [`configs/v2/recall.lock.yaml`](../../configs/v2/recall.lock.yaml) |\n"
    ) in written


def test_a_section_that_describes_one_sort_of_file_has_one_column() -> None:
    written = write_text("## 1. Aim\n\n{{describes: configs/v2/rank.lock.yaml}}\n", REPORT, PARTS)
    assert (
        "| Locks that this section describes |\n|---|\n| [`configs/v2/rank.lock.yaml`]" in written
    )


# ---------------------------------------------------------------- the written text


def test_an_unknown_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="not declared.*lost"):
        fill("{{lost}}", NUMBERS)
    with pytest.raises(ValueError, match="figures that are not declared.*lost"):
        write_text("{{figure:lost}}", REPORT, PARTS)
    with pytest.raises(ValueError, match="figures that it does not show.*cost"):
        write_text("{{see:cost}}", REPORT, PARTS)
    with pytest.raises(ValueError, match="nothing fills"):
        write_text("{{Map-Blend}}", REPORT, PARTS)


def test_a_text_holds_every_number_in_its_place() -> None:
    report = write_text(SOURCE_TEXT, REPORT, PARTS)
    assert "It costs 3.64 USD." in report
    assert "- v2 scores 0.041464,\n  see Figure 2." in report
    assert "| gain | +5.88% |" in report
    # A figure is a picture with its caption; brackets would end the alternative text early.
    assert "![Bars (by week): +5.88%.](figures/weeks.png)\n\n**Figure 1.** By week." in report
    assert "![Bars by stage.](figures/cost.png)\n\n**Figure 2.** By stage." in report
    assert "One seed." not in report  # the note is in the picture
    assert "{{" not in report


def test_a_text_that_is_written_elsewhere_keeps_its_links_and_pictures() -> None:
    source_text = "See [the report](v2/report.md#1-summary).\n\n{{figure:cost}}\n"
    written = write_text(source_text, README, PARTS)
    assert "See [the report](docs/v2/report.md#1-summary)." in written
    assert "](docs/v2/figures/cost.png)" in written


def test_the_table_of_the_sources_says_where_their_numbers_are_shown() -> None:
    report = write_text(SOURCE_TEXT + "\n{{sources}}\n", REPORT, PARTS)
    assert "| `results/a.csv` | the scores | 2 | section 1, figure 1 |" in report
    assert "| `configs/lock.yaml` | the settings | 1 | section 1, figure 1 |" in report
    # In the report's own order: what stands above section 1 comes first.
    assert f"| `results/cost.csv` | the cost | 1 | {HEAD}, figure 2 |" in report


def test_the_table_of_the_sources_holds_only_what_the_text_rests_on() -> None:
    # `gain` is made of `map_blend`, so two numbers rest on the scores; nothing here is a cost.
    report = write_text("## 1. Summary\n\n{{gain}}\n\n{{sources}}\n", REPORT, PARTS)
    assert "| `results/a.csv` | the scores | 2 | section 1 |" in report
    assert "results/cost.csv" not in report


def test_the_table_of_the_forms_has_a_row_for_every_kind_that_is_shown() -> None:
    report = write_text("- {{usd}}\n\n{{forms}}\n", REPORT, PARTS)
    assert "| a cost of a stage, a run or a bill | USD, two decimals | 3.64 |" in report
    assert "MAP@12" not in report  # declared, but this text does not show it
