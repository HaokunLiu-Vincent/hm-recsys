"""What a figure was drawn from, and whether it still holds (hmrec.report_v2.figure_record)."""

import struct
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.report_v2.figure_record import (
    INPUT_COLUMNS,
    PNG_SIGNATURE,
    FigureInputs,
    Material,
    code_sha256,
    different_files,
    numbers_drawn,
    outdated_inputs,
    png_size,
)
from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import FigureSpec

GAIN = Number("gain", "+5.88%", 0.0587612, "change", "the gain", ("results/a.csv",), "value")
DAY = Number("day", "26 Aug 2020", "2020-08-26", "day", "a day", ("configs/a.yaml",), "start")
NUMBERS = {"gain": GAIN, "day": DAY}
NAMES = {"systems": {"v1": {"words": "v1"}, "blend": {"words": "Blend (served)"}}}
TASKS = ({"task": "train", "minutes": "4.0"}, {"task": "publish", "minutes": "1.5"})
MATERIAL = Material(NUMBERS, NAMES, {"tasks": TASKS})
FIGURE = FigureSpec("weeks", "v2 is {{gain}} ahead", "From {{day}} on.", "By week.", "Bars.")


def _drawn_rows() -> list[dict[str, str]]:
    """The inputs of a figure that uses one of each sort."""
    inputs = FigureInputs(FIGURE, MATERIAL)
    assert inputs.title == "v2 is +5.88% ahead"
    assert inputs.note == "From 26 Aug 2020 on."
    assert inputs.items("systems") == ("v1", "blend")
    assert inputs.word("systems", "blend", "words") == "Blend (served)"
    assert (inputs.shown("gain"), inputs.value("gain")) == ("+5.88%", 0.0587612)
    assert inputs.shown("day") == "26 Aug 2020"
    assert [row["task"] for row in inputs.series("tasks")] == ["train", "publish"]
    return inputs.rows()


def test_everything_a_figure_takes_is_written_down_once() -> None:
    rows = _drawn_rows()
    assert [(row["what"], row["name"]) for row in rows] == [
        ("title", "title"),
        ("note", "note"),
        ("list", "systems"),
        ("word", "systems.blend.words"),
        ("number", "gain"),
        ("number", "day"),
        ("series", "tasks"),
    ]
    assert all(tuple(row) == INPUT_COLUMNS and row["figure"] == "weeks" for row in rows)
    assert (rows[4]["text"], rows[4]["value"]) == ("+5.88%", "0.0587612")
    assert (rows[6]["text"], len(rows[6]["value"])) == ("2 rows", 64)  # a sha256 of its cells
    assert numbers_drawn(rows) == {"weeks": ["gain", "day"]}


def test_a_figure_holds_while_nothing_changed() -> None:
    assert outdated_inputs(_drawn_rows(), [FIGURE], MATERIAL) == []


def test_a_changed_number_makes_the_figure_old() -> None:
    # The last digits do not show, but they move the mark: the full value is compared, too.
    moved = replace(MATERIAL, numbers={**NUMBERS, "gain": replace(GAIN, value=0.0587613)})
    assert len(outdated_inputs(_drawn_rows(), [FIGURE], moved)) == 1
    other = {**NUMBERS, "gain": replace(GAIN, value=0.0312, shown="+3.12%")}
    changed = outdated_inputs(_drawn_rows(), [FIGURE], replace(MATERIAL, numbers=other))
    assert changed == [
        "weeks: title title was drawn as 'v2 is +5.88% ahead' and is 'v2 is +3.12% ahead' now",
        "weeks: number gain was drawn as '+5.88%' and is '+3.12%' now",
    ]


def test_a_changed_name_list_title_or_note_makes_the_figure_old() -> None:
    rows = _drawn_rows()
    renamed = {"systems": {**NAMES["systems"], "blend": {"words": "Both"}}}
    assert len(outdated_inputs(rows, [FIGURE], replace(MATERIAL, names=renamed))) == 1
    longer = {"systems": {**NAMES["systems"], "dcnv2": {"words": "DCNv2"}}}
    assert len(outdated_inputs(rows, [FIGURE], replace(MATERIAL, names=longer))) == 1
    retitled = replace(FIGURE, title="v2 wins by {{gain}}")
    assert len(outdated_inputs(rows, [retitled], MATERIAL)) == 1
    noted = replace(FIGURE, note="Since {{day}}.")
    assert len(outdated_inputs(rows, [noted], MATERIAL)) == 1
    # The caption and the alternative text stand beside the picture, not in it.
    assert outdated_inputs(rows, [replace(FIGURE, caption="Else.", alt="Else.")], MATERIAL) == []


def test_a_changed_cell_of_a_series_makes_the_figure_old() -> None:
    changed = replace(MATERIAL, series={"tasks": (TASKS[0], {**TASKS[1], "minutes": "1.6"})})
    found = outdated_inputs(_drawn_rows(), [FIGURE], changed)
    assert [line.partition(" was")[0] for line in found] == ["weeks: series tasks"]


def test_an_input_that_is_gone_makes_the_figure_old() -> None:
    without_day = replace(MATERIAL, numbers={"gain": GAIN})
    plain = replace(FIGURE, note="No day here.")
    assert "weeks: number day is not there any more" in outdated_inputs(
        _drawn_rows(), [plain], without_day
    )
    without_series = replace(MATERIAL, series={})
    assert outdated_inputs(_drawn_rows(), [FIGURE], without_series) == [
        "weeks: series tasks is not there any more"
    ]
    assert len(outdated_inputs(_drawn_rows(), [], MATERIAL)) == 7  # no such figure


def test_the_code_of_a_figure_has_one_hash(tmp_path: Path) -> None:
    tools, own = tmp_path / "drawing.py", tmp_path / "figure.py"
    tools.write_text("WIDTH = 7\n", encoding="utf-8")
    own.write_text("def draw(): ...\n", encoding="utf-8")
    before = code_sha256((tools, own))
    assert before == code_sha256((tools, own))
    tools.write_text("WIDTH = 8\n", encoding="utf-8")
    assert code_sha256((tools, own)) != before


def test_a_figure_drawn_again_is_compared_by_its_bytes() -> None:
    drawn = [{"figure": "weeks", "sha256": "aa"}, {"figure": "cost", "sha256": "bb"}]
    assert different_files(drawn, [*drawn]) == []
    assert different_files(drawn, [drawn[0], {"figure": "cost", "sha256": "cc"}]) == ["cost"]
    assert different_files(drawn, []) == ["weeks", "cost"]  # nothing is committed yet


def test_the_size_of_a_picture_is_read_from_its_first_bytes(tmp_path: Path) -> None:
    picture = tmp_path / "a.png"
    # The signature, the length and the name of the first chunk (8 bytes), then width and height.
    picture.write_bytes(PNG_SIGNATURE + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1584, 960))
    assert png_size(picture) == (1584, 960)
    picture.write_bytes(b"<svg xmlns='...'></svg>      ")
    with pytest.raises(ValueError, match="is no PNG file"):
        png_size(picture)
