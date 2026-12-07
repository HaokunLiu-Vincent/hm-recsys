"""The result tables of v2-s4-m0, each written once (docs/proposal.md §5.10).

A job that stopped after it wrote a table and before it finished is started again with the
same command; it then finds the table it wrote and checks that it holds the same rows instead
of writing it a second time (an existing table is never replaced).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.recall_diagnosis.records import write_new_table


def write_once(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    """Write the table, or check that the existing one holds exactly these rows.

    Raises:
        ValueError: If the table exists with other rows.
    """
    if not path.exists():
        write_new_table(path, columns, rows)
        return
    expected = [{column: str(row[column]) for column in columns} for row in rows]
    if read_rows(path, columns) != expected:
        raise ValueError(f"{path} exists with other rows; it is never replaced")
