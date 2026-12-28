"""The report's text on its way into a Word file (hmrec.report_v2.word; v2-s7-m3).

pandoc is not here (ci has none), so the texts below are written as pandoc 3.15 reads them.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from hmrec.config import load_yaml
from hmrec.report_v2.word import (
    CONFIG,
    WordSettings,
    column_widths,
    load_word_settings,
    on_github,
    parse_word_settings,
    plain_text,
    prepared,
    printed_text,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SETTINGS = replace(load_word_settings(CONFIGS), text="docs/v2/report.md", branch="main",
                   repository="https://example.org/project", language="en-GB",
                   note="A copy of {original}, by script.")  # fmt: skip
GITHUB = "https://example.org/project"
NONE = ["", [], []]  # the attributes of a node: no name, no class, no other


def words(text: str) -> list[Any]:
    """A text as pandoc reads it: words with spaces between them."""
    nodes: list[Any] = []
    for word in text.split():
        nodes += [{"t": "Space"}] * bool(nodes) + [{"t": "Str", "c": word}]
    return nodes


def para(*nodes: Any) -> Any:
    return {"t": "Para", "c": list(nodes)}


def heading(level: int, text: str) -> Any:
    return {"t": "Header", "c": [level, NONE, words(text)]}


def html(tag: str) -> Any:
    return {"t": "RawInline", "c": ["html", tag]}


def picture(target: str, alt: str) -> Any:
    return {"t": "Image", "c": [NONE, words(alt), [target, ""]]}


def table(*rows: tuple[str, ...]) -> Any:
    """A table whose first row is its head."""
    read = [[NONE, [[NONE, {"t": "AlignDefault"}, 1, 1, [{"t": "Plain", "c": words(cell)}]]
                    for cell in row]] for row in rows]  # fmt: skip
    columns = [[{"t": "AlignDefault"}, {"t": "ColWidthDefault"}] for _ in rows[0]]
    return {"t": "Table", "c": [NONE, [None, []], columns, [NONE, read[:1]],
                                [[NONE, 0, [], read[1:]]], [NONE, []]]}  # fmt: skip


def through(*blocks: Any, settings: WordSettings = SETTINGS) -> Any:
    """A report with a title and these blocks, as it leaves prepared()."""
    comment = {"t": "RawBlock", "c": ["html", "<!-- written by a script -->"]}
    text = {"pandoc-api-version": [1, 24], "meta": {}, "blocks": [comment, heading(1, "A report"),
                                                                  *blocks]}  # fmt: skip
    return prepared(text, settings)


def test_the_first_heading_is_the_title_and_the_others_move_up() -> None:
    text = through(heading(2, "1. Summary"), heading(3, "The weeks"))
    assert plain_text(text["meta"]["title"]) == "A report"
    assert text["meta"]["lang"] == {"t": "MetaString", "c": "en-GB"}
    assert [block["c"][0] for block in text["blocks"] if block["t"] == "Header"] == [1, 2]
    with pytest.raises(ValueError, match="does not begin with its title"):
        prepared({"blocks": [heading(2, "1. Summary")]}, SETTINGS)


def test_the_note_below_the_title_names_the_original_and_leads_to_it() -> None:
    note = through(heading(2, "1. Summary"))["blocks"][0]
    assert plain_text(note) == "A copy of docs/v2/report.md, by script."
    link = next(node for node in note["c"] if node["t"] == "Link")
    assert link["c"][2][0] == f"{GITHUB}/blob/main/docs/v2/report.md"


@pytest.mark.parametrize(
    ("target", "leads_to"),
    [
        ("record.md#9-cost", f"{GITHUB}/blob/main/docs/v2/record.md#9-cost"),
        ("../../configs/v2/rank.lock.yaml", f"{GITHUB}/blob/main/configs/v2/rank.lock.yaml"),
        ("../../results/v2_s1_m0/", f"{GITHUB}/tree/main/results/v2_s1_m0/"),  # a folder
        ("#1-summary", "#1-summary"),  # a place in the report itself
        ("https://example.org/x", "https://example.org/x"),
    ],
)
def test_a_link_to_a_file_of_the_repository_leads_to_github(target: str, leads_to: str) -> None:
    assert on_github(target, SETTINGS) == leads_to
    text = through(para({"t": "Link", "c": [NONE, words("the place"), [target, ""]]}))
    assert text["blocks"][1]["c"][0]["c"][2][0] == leads_to


def test_a_picture_and_the_caption_below_it_become_one_figure() -> None:
    caption = para({"t": "Strong", "c": words("Figure 1.")}, {"t": "Space"}, *words("The weeks."))
    text = through(para(picture("figures/weeks.png", "Bars by week")), caption, para(*words("On.")))
    figure = text["blocks"][1]
    assert figure["t"] == "Figure"
    assert plain_text(figure["c"][1]) == "Figure 1. The weeks."
    shown = figure["c"][2][0]["c"][0]
    assert (plain_text(shown["c"][1]), shown["c"][2][0]) == ("Bars by week", "weeks.png")
    # The description of a picture is not printed.
    assert printed_text(text).endswith("by script.Figure 1. The weeks.On.")


def test_a_picture_without_a_caption_is_refused() -> None:
    shown = para(picture("figures/weeks.png", "Bars"))
    for below in ([], [para(*words("The next paragraph."))]):
        with pytest.raises(ValueError, match="no caption below the picture figures/weeks.png"):
            through(shown, *below)


def test_small_print_gets_a_style_and_other_html_is_refused() -> None:
    block = through(para(html("<sub>"), *words("One seed."), html("</sub>")))["blocks"][1]
    assert block["t"] == "Div" and block["c"][0][2] == [["custom-style", "Small Print"]]
    assert block["c"][1] == [para(*words("One seed."))]
    with pytest.raises(ValueError, match="<br>"):
        through(para(*words("One"), html("<br>")))


def test_a_day_stays_on_one_line() -> None:
    day = {
        "t": "Str",
        "c": "3\u00a0Jun\u00a02020",
    }  # its two spaces are of the sort without a break
    space, line_end = {"t": "Space"}, {"t": "SoftBreak"}
    text = through(
        para(*words("Until (3 Jun 2020), and on 30"), line_end, *words("Jun 2020: 3 in June.")),
        table(("From", "Weeks"), ("3 Jun 2020", "4")),
    )
    with_signs = [{"t": "Str", "c": f"{before}\u00a0Jun\u00a02020{after}"}
                  for before, after in (("(3", "),"), ("30", ":"))]  # fmt: skip
    assert text["blocks"][1] == para(*words("Until"), space, with_signs[0], space, *words("and on"),
                                     space, with_signs[1], space, *words("3 in June."))  # fmt: skip
    cells = [cell[4][0]["c"][1] for cell in text["blocks"][2]["c"][4][0][3][0][1]]
    assert cells == [[para(day)], [para(*words("4"))]]


def test_a_table_gets_its_widths_a_bold_head_and_its_style() -> None:
    # 100 letters on a line: 72 points take 2.54 cm, and a letter 0.55 * 10 = 5.5 points.
    wide = replace(SETTINGS, paper_cm=(550 * 2.54 / 72 + 0.001, 30.0), margin_cm=0.0,
                   table_points=10.0)  # fmt: skip
    text = through(table(("Model", "Score"), ("LightGBM alone", "0.040898")), settings=wide)
    _, _, columns, head, bodies, _ = text["blocks"][1]["c"]
    # "LightGBM alone" has 14 letters and "0.040898" 8; the margins of a cell take 3 more.
    assert [width["c"] for _, width in columns] == [0.17, 0.11]
    cell = head[1][0][1][0][4][0]
    assert cell["c"][0][2] == [["custom-style", "Table Text"]]
    assert cell["c"][1] == [para({"t": "Strong", "c": words("Model")})]
    assert bodies[0][3][0][1][1][4][0]["c"][1] == [para(*words("0.040898"))]


def test_a_wide_table_keeps_every_word_whole() -> None:
    sentence = "one two three four five six seven"  # 33 letters, the longest word has 5
    # On 40 letters: 5 + 3 and 8 + 3 for the longest words. The 21 left go to the first column,
    # because the second one lacks nothing.
    assert column_widths([[sentence], ["0.041464"]], 40) == [29 / 40, 11 / 40]
    # A day is one word: its spaces are of the sort at which no line ends. So it asks for 10 + 3.
    day = "3\u00a0Jun\u00a02020"
    assert column_widths([[sentence], [day]], 40) == [27 / 40, 13 / 40]
    # A path of 60 letters may break: it asks for 34 of them, and so does its column.
    path, few = "x" * 60, "y" * 10
    # 34 + 3 and 10 + 3 of 60 letters, and the first column lacks the other 26: it gets the 10 left.
    assert column_widths([[path], [few]], 60) == [47 / 60, 13 / 60]
    with pytest.raises(ValueError, match="3 columns do not fit on 30 letters"):
        column_widths([["a" * 10], ["b" * 10], ["c" * 10]], 30)


def test_the_settings_are_checked() -> None:
    raw = load_yaml(CONFIGS / CONFIG)
    settings = parse_word_settings({**raw, "day": date(2026, 12, 27)})
    assert settings.clock == str(20814 * 24 * 60 * 60)  # 27 Dec 2026 is day 20,814 after 1 Jan 1970
    assert settings.line_cm == pytest.approx(21.0 - 2 * 2.2)
    with pytest.raises(ValueError, match="names the original"):
        parse_word_settings({**raw, "note": "A copy."})
    with pytest.raises(ValueError, match="colour"):
        parse_word_settings({**raw, "colour": "red"})
