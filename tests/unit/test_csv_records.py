"""Tests for hmrec.csv_records: append-only result tables with a fixed header."""

from pathlib import Path
from typing import Any

import pytest

from hmrec.csv_records import append_row, append_rows, read_rows

COLUMNS = ("fold", "value")


def test_rows_are_appended_and_read_back_as_text(tmp_path: Path) -> None:
    path = tmp_path / "results" / "table.csv"
    assert read_rows(path, COLUMNS) == []  # no file yet
    append_row(path, COLUMNS, {"fold": "F1", "value": repr(0.1 + 0.2)})
    append_row(path, COLUMNS, {"fold": "F2", "value": "x,y"})  # a comma is quoted, not split
    rows = read_rows(path, COLUMNS)
    assert rows == [{"fold": "F1", "value": "0.30000000000000004"}, {"fold": "F2", "value": "x,y"}]
    # repr() text reads back as exactly the same float64.
    assert float(rows[0]["value"]) == 0.1 + 0.2
    # One header line and two rows: the first row was not rewritten.
    assert path.read_text(encoding="utf-8").splitlines()[0] == "fold,value"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_other_columns_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    with pytest.raises(ValueError, match="row has columns"):
        append_row(path, COLUMNS, {"fold": "F1"})
    with pytest.raises(ValueError, match="row has columns"):
        append_row(path, COLUMNS, {"value": "1", "fold": "F1"})  # wrong order
    assert not path.exists()  # nothing was written
    append_row(path, COLUMNS, {"fold": "F1", "value": "1"})
    with pytest.raises(ValueError, match="has columns"):
        read_rows(path, ("fold", "value", "extra"))
    with pytest.raises(ValueError, match="has columns"):
        append_row(path, ("fold", "other"), {"fold": "F1", "other": "1"})


def test_several_rows_are_one_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A table in a mounted bucket is uploaded whole on every opening for appending: 207 rows took
    # o8-publish 207 uploads in v2-s6-m2. Several rows of one event open the file once.
    opened: list[str] = []
    real = Path.open

    def counted(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        opened.append(mode)
        return real(self, mode, *args, **kwargs)

    path = tmp_path / "results" / "table.csv"
    rows = [{"fold": f"F{number}", "value": "x,y"} for number in range(5)]
    monkeypatch.setattr(Path, "open", counted)
    append_rows(path, COLUMNS, rows)
    append_rows(path, COLUMNS, rows[:2])
    assert opened.count("a") == 2  # one opening per event, however many rows
    monkeypatch.undo()
    assert read_rows(path, COLUMNS) == [*rows, *rows[:2]]
    # The bytes are what one append per row writes.
    single = tmp_path / "single.csv"
    for row in [*rows, *rows[:2]]:
        append_row(single, COLUMNS, row)
    assert path.read_bytes() == single.read_bytes()


def test_a_wrong_row_among_several_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    with pytest.raises(ValueError, match="row has columns"):
        append_rows(path, COLUMNS, [{"fold": "F1", "value": "1"}, {"fold": "F2"}])
    append_rows(path, COLUMNS, [])
    assert not path.exists()
