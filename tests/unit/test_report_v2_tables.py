"""Reading one value from a committed file (hmrec.report_v2.tables; v2-s7-m2)."""

from pathlib import Path
from typing import Any

import pytest

from hmrec.report_v2.tables import (
    FILE_COLUMN,
    SourceFiles,
    matching_rows,
    number_inside,
    on_the_line,
    taken,
    value_at,
)

ROWS = [
    {"week": "T1", "name": "blend", "hits": "3", "queries": "10"},
    {"week": "T2", "name": "blend", "hits": "9", "queries": "20"},
    {"week": "T2", "name": "v1", "hits": "6", "queries": "20"},
]
LOCK: dict[str, Any] = {
    "measured": {"blend": {"map": 0.25}, "seeds": [0.2, 0.3, 0.7]},
    "depths": [{"budget": 800, "recall": 0.44}, {"budget": 1500, "recall": 0.57}],
    "columns": [{"group": "f0"}, {"group": "f1"}, {"group": "f1"}],
}


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_rows_are_found_by_their_cells() -> None:
    assert len(matching_rows(ROWS, {"name": ("blend",)})) == 2
    assert len(matching_rows(ROWS, {"week": ("T1", "T2"), "name": ("v1",)})) == 1
    assert len(matching_rows(ROWS, {"name": ("bl*",)})) == 2  # begins like it
    assert len(matching_rows(ROWS, {})) == 3


def test_a_missing_column_row_or_table_is_an_error() -> None:
    with pytest.raises(ValueError, match="no column"):
        matching_rows(ROWS, {"order": ("blend",)})
    with pytest.raises(ValueError, match="no row matches"):
        matching_rows(ROWS, {"week": ("T4",)})
    with pytest.raises(ValueError, match="no rows"):
        matching_rows([], {})


def test_what_a_number_takes_from_its_rows() -> None:
    blend = ROWS[:2]
    assert taken(ROWS[:1], "value", "hits", "") == "3"  # the text of the cell
    assert taken(blend, "count", "", "") == 2.0
    assert taken(blend, "sum", "hits", "") == 12.0
    assert taken(blend, "mean", "hits", "") == 6.0
    assert taken(blend, "max", "hits", "") == 9.0
    # pooled over the customers: (3 + 9) / (10 + 20), not the mean of 0.3 and 0.45
    assert taken(blend, "ratio", "hits", "queries") == pytest.approx(0.4)


def test_one_value_must_be_the_only_one() -> None:
    with pytest.raises(ValueError, match="2 rows match"):
        taken(ROWS[:2], "value", "hits", "")
    with pytest.raises(ValueError, match="no column"):
        taken(ROWS, "sum", "clicks", "")


def test_a_curve_is_read_on_a_straight_line_between_two_rows() -> None:
    # A list of 100 articles finds 0.20 of the purchases, one of 300 finds 0.30: one of 250 lies
    # three quarters of the way, 0.275. The rows need not be in order.
    curve = [
        {"length": "300", "found": "0.30"},
        {"length": "100", "found": "0.20"},
        {"length": "400", "found": "0.32"},
    ]
    assert on_the_line(curve, "found", "length", 250.0) == pytest.approx(0.275)
    assert on_the_line(curve, "found", "length", 100.0) == 0.20
    assert on_the_line(curve, "found", "length", 300.0) == 0.30
    assert on_the_line(curve, "found", "length", 400.0) == 0.32


def test_nothing_is_read_beyond_the_ends_of_a_curve() -> None:
    curve = [{"length": "100", "found": "0.20"}, {"length": "300", "found": "0.30"}]
    for place in (99.0, 301.0):
        with pytest.raises(ValueError, match="outside the curve"):
            on_the_line(curve, "found", "length", place)
    with pytest.raises(ValueError, match="outside the curve"):
        on_the_line(curve[:1], "found", "length", 100.0)
    with pytest.raises(ValueError, match="the same length"):
        on_the_line([*curve, {"length": "300", "found": "0.31"}], "found", "length", 200.0)
    with pytest.raises(ValueError, match="no column 'share'"):
        on_the_line(curve, "share", "length", 200.0)


def test_a_path_into_a_document() -> None:
    assert value_at(LOCK, "measured.blend.map", "value") == "0.25"
    assert value_at(LOCK, "depths[budget=1500].recall", "value") == "0.57"
    assert value_at(LOCK, "measured.seeds[1]", "value") == "0.3"
    assert value_at(LOCK, "measured.seeds", "max") == 0.7
    assert value_at(LOCK, "measured.seeds", "mean") == pytest.approx(0.4)
    assert value_at(LOCK, "columns", "count") == 3.0
    assert value_at(LOCK, "columns[group=f1]", "count") == 2.0


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("measured.lightgbm.map", "no 'lightgbm' there"),
        ("measured.blend", "not one value"),
        ("columns[group=f1].group", "2 items have"),
        ("depths[budget=900].recall", "0 items have"),
        ("measured[0]", "no list"),
        ("measured..blend", "not a path"),
    ],
)
def test_a_path_that_names_no_single_value_is_refused(path: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        value_at(LOCK, path, "value")


def test_a_number_inside_a_text() -> None:
    assert number_inside("1312847 of 1371980 identical", r"^(\d+) of") == "1312847"
    with pytest.raises(ValueError, match="is not in"):
        number_inside("none identical", r"^(\d+) of")


def test_tables_of_one_form_are_read_as_one(tmp_path: Path) -> None:
    _write(tmp_path, "results/m1/jobs.csv", "job,usd\na,1\n")
    _write(tmp_path, "results/m2/jobs.csv", "job,usd,gpu\nb,2,yes\n")
    files = SourceFiles(tmp_path)
    rows = files.table("results/m*/jobs.csv", files=2)
    assert [(row["job"], row["gpu"], row[FILE_COLUMN]) for row in rows] == [
        ("a", "", "results/m1/jobs.csv"),
        ("b", "yes", "results/m2/jobs.csv"),
    ]


def test_a_new_file_of_that_form_is_never_read_unnoticed(tmp_path: Path) -> None:
    _write(tmp_path, "results/m1/jobs.csv", "job,usd\na,1\n")
    with pytest.raises(ValueError, match="1 files are .* and 2 are declared"):
        SourceFiles(tmp_path).table("results/m*/jobs.csv", files=2)


def test_documents_are_yaml_or_json(tmp_path: Path) -> None:
    _write(tmp_path, "configs/a.yaml", "depth: 800\n")
    _write(tmp_path, "results/b.json", '{"files": [1, 2]}')
    files = SourceFiles(tmp_path)
    assert files.document("configs/a.yaml") == {"depth": 800}
    assert value_at(files.document("results/b.json"), "files", "count") == 2.0
