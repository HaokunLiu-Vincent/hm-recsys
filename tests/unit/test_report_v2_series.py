"""Rows that a figure draws one by one (hmrec.report_v2.series; v2-s7-m2)."""

from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.report_v2.series import read_series, series_sha256
from hmrec.report_v2.settings import SeriesSpec, Source
from hmrec.report_v2.tables import SourceFiles

JOBS = """name,kind,minutes,usd
train,task,4.0,0.10
the run,run,6.0,
publish,task,1.5,0.02
"""
SOURCES = {"jobs": Source("results/jobs.csv", "every job")}
TASKS = SeriesSpec("tasks", "every task", "jobs", {"kind": ("task",)}, ("name", "minutes"))


@pytest.fixture
def files(tmp_path: Path) -> SourceFiles:
    """A repository with one table."""
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "jobs.csv").write_text(JOBS, encoding="utf-8")
    return SourceFiles(tmp_path)


def test_a_series_holds_its_rows_in_order_with_its_columns_only(files: SourceFiles) -> None:
    assert read_series([TASKS], SOURCES, files) == {
        "tasks": ({"name": "train", "minutes": "4.0"}, {"name": "publish", "minutes": "1.5"})
    }


def test_a_series_without_a_row_or_a_column_is_an_error(files: SourceFiles) -> None:
    with pytest.raises(ValueError, match="series.tasks"):
        read_series([replace(TASKS, rows={"kind": ("shard",)})], SOURCES, files)
    with pytest.raises(ValueError, match=r"series.tasks: no column \['hours'\]"):
        read_series([replace(TASKS, columns=("name", "hours"))], SOURCES, files)


def test_every_cell_of_a_series_is_in_its_hash(files: SourceFiles) -> None:
    rows = read_series([TASKS], SOURCES, files)["tasks"]
    assert series_sha256(rows) == series_sha256([dict(row) for row in rows])
    assert series_sha256(rows) != series_sha256([rows[0], {**rows[1], "minutes": "1.6"}])
    assert series_sha256(rows) != series_sha256(rows[::-1])  # the order is drawn, too
