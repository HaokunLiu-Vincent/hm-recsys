"""The declared texts, numbers, sources, series and figures (hmrec.report_v2.settings; v2-s7-m2)."""

import copy
from typing import Any

import pytest

from hmrec.report_v2.settings import parse_report_settings

CONFIG: dict[str, Any] = {
    "texts": {"report": {"source": "docs/report.source.md", "file": "docs/report.md"},
              "readme": {"source": "docs/readme.source.md", "file": "README.md"}},
    "sources": {
        "scores": {"file": "results/scores.csv", "holds": "the scores by week"},
        "jobs": {"file": "results/m*/jobs.csv", "files": 2, "holds": "every job"},
        "lock": {"file": "configs/lock.yaml", "holds": "the locked settings"},
    },
    "names": {
        "weeks": {"t1": "T1", "t2": "T2"},
        "systems": ["v1", "blend"],
        "channels": {"r6": {"row": "r6_twotower", "words": "Two-tower model"}},
    },
    "numbers": {
        "map_{system}_{week}": {
            "each": {"system": "systems", "week": "weeks"},
            "what": "MAP@12 of {system} in {week.row}",
            "kind": "map",
            "source": "scores",
            "rows": {"week": "{week.row}", "name": ["{system}", "all"]},
            "column": "value",
        },
        "depth": {"what": "the depth", "kind": "count", "source": "lock", "at": "depth"},
        "gain": {"what": "the gain", "kind": "change", "formula": "map_blend_t1 / map_v1_t1 - 1"},
    },
    "series": {
        "tasks": {"what": "every task", "source": "jobs", "rows": {"kind": "task"},
                  "columns": ["name", "minutes"]},
    },
    "figures": {
        "weeks": {"title": "v2 is\n ahead", "note": "One seed.", "caption": "By week.",
                  "alt": "Bars by week."},
        "cost": {"title": "Cheap", "note": "In USD.", "caption": "By stage.", "alt": "Bars."},
    },
}  # fmt: skip


def _changed(*path: str, value: Any) -> dict[str, Any]:
    """The example with one entry replaced; None removes it."""
    config = copy.deepcopy(CONFIG)
    inside = config
    for name in path[:-1]:
        inside = inside[name]
    if value is None:
        del inside[path[-1]]
    else:
        inside[path[-1]] = value
    return config


def test_an_entry_with_each_stands_for_one_number_per_item() -> None:
    settings = parse_report_settings(CONFIG)
    keys = [spec.key for spec in settings.numbers]
    assert keys == ["map_v1_t1", "map_v1_t2", "map_blend_t1", "map_blend_t2", "depth", "gain"]
    first = settings.numbers[0]
    assert first.what == "MAP@12 of v1 in T1"
    assert first.rows == {"week": ("T1",), "name": ("v1", "all")}
    assert first.take == "value"


def test_a_list_of_names_has_fields_and_a_plain_text_is_its_row() -> None:
    names = parse_report_settings(CONFIG).names
    assert names["channels"]["r6"]["words"] == "Two-tower model"
    assert names["systems"]["blend"]["row"] == "blend"
    assert names["weeks"]["t2"]["row"] == "T2"


def test_a_text_says_where_its_source_text_and_its_file_lie() -> None:
    readme = parse_report_settings(CONFIG).texts["readme"]
    assert (readme.name, readme.source, readme.file) == (
        "readme", "docs/readme.source.md", "README.md")  # fmt: skip
    with pytest.raises(ValueError, match="file"):
        parse_report_settings(_changed("texts", "readme", "file", value=None))


def test_a_source_may_stand_for_several_tables() -> None:
    sources = parse_report_settings(CONFIG).sources
    assert sources["jobs"].files == 2
    assert sources["scores"].files == 1


def test_the_figures_keep_the_order_of_the_config() -> None:
    weeks, cost = parse_report_settings(CONFIG).figures
    assert (weeks.name, weeks.title) == ("weeks", "v2 is ahead")  # one line, however it is broken
    assert (cost.note, cost.caption, cost.alt) == ("In USD.", "By stage.", "Bars.")


@pytest.mark.parametrize("field", ["title", "note", "caption", "alt"])
def test_a_figure_has_every_word_a_reader_needs(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        parse_report_settings(_changed("figures", "cost", field, value=None))


def test_a_series_names_rows_and_columns_of_a_declared_table() -> None:
    (tasks,) = parse_report_settings(CONFIG).series
    assert (tasks.name, tasks.source) == ("tasks", "jobs")
    assert tasks.rows == {"kind": ("task",)}
    assert tasks.columns == ("name", "minutes")
    with pytest.raises(ValueError, match="not declared.*bills"):
        parse_report_settings(_changed("series", "tasks", "source", value="bills"))
    with pytest.raises(ValueError, match="columns"):
        parse_report_settings(_changed("series", "tasks", "columns", value=None))


def test_a_key_is_declared_once() -> None:
    twice = {"what": "the same key", "kind": "map", "source": "lock", "at": "depth"}
    with pytest.raises(ValueError, match="declared twice.*map_v1_t1"):
        parse_report_settings(_changed("numbers", "map_v1_t1", value=twice))


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"formula": "1 + 1", "source": "lock"}, "neither a formula, a path nor a table's cell"),
        ({"source": "scores", "column": "value"}, "neither a formula, a path nor a table's cell"),
        ({"source": "lock", "at": "depth", "column": "value"}, "neither a formula"),
        ({"source": "scores", "rows": {}, "column": "value", "along": "week"}, "nor a place on"),
        ({"source": "scores", "rows": {}, "take": "median"}, "take is one of"),
        ({"source": "bills", "at": "usd"}, "not declared"),
        ({"source": "lock", "at": "{week.row}"}, "is not in `each`"),
    ],
)
def test_a_number_is_declared_in_one_of_four_ways(entry: dict[str, Any], message: str) -> None:
    number = {"what": "a number", "kind": "count", **entry}
    with pytest.raises(ValueError, match=message):
        parse_report_settings(_changed("numbers", "depth", value=number))


def test_a_key_can_stand_in_the_text() -> None:
    number = {"what": "a number", "kind": "count", "formula": "1 + 1"}
    with pytest.raises(ValueError, match="a key is made of"):
        parse_report_settings(_changed("numbers", "Depth-2", value=number))


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValueError, match="hold"):
        parse_report_settings(_changed("sources", "lock", "hold", value="a typing mistake"))
