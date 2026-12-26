"""Rows of committed tables that a figure draws one by one (v2-s7-m2).

A figure that shows every task of a run has too many values for the table of the numbers. It takes
a series instead: some rows and columns of one committed table, declared in
configs/v2/final_report.yaml. What such a figure says in words are numbers like all others.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence

from hmrec.report_v2.settings import SeriesSpec, Source
from hmrec.report_v2.tables import Row, SourceFiles, matching_rows


def read_series(
    specs: Sequence[SeriesSpec], sources: Mapping[str, Source], files: SourceFiles
) -> dict[str, tuple[Row, ...]]:
    """The rows of every declared series.

    Args:
        specs: The series.
        sources: Short name -> source.
        files: The reader of the committed files.

    Returns:
        Name -> its rows in the table's order, each with the declared columns only.

    Raises:
        ValueError: If no row matches, or a column is not there. The message names the series.
    """
    return {spec.name: _rows_of(spec, sources[spec.source], files) for spec in specs}


def _rows_of(spec: SeriesSpec, source: Source, files: SourceFiles) -> tuple[Row, ...]:
    """The rows of one series."""
    try:
        rows = matching_rows(files.table(source.file, source.files), spec.rows)
        missing = [column for column in spec.columns if column not in rows[0]]
        if missing:
            raise ValueError(f"no column {missing}; the columns are {list(rows[0])}")
    except ValueError as error:
        raise ValueError(f"series.{spec.name}: {error}") from error
    return tuple({column: row[column] for column in spec.columns} for row in rows)


def series_sha256(rows: Sequence[Row]) -> str:
    """One sha256 over every cell of a series, so that a changed cell is found."""
    text = json.dumps([dict(row) for row in rows], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
