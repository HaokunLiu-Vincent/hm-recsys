"""The tables of v2-s5-m4, each written once (results/v2_s5_m4/).

A table that exists is never replaced: writing it again passes only if it holds exactly the same
rows, so a command run twice checks its earlier output instead of changing it.

This module imports neither polars, torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from hmrec.csv_records import read_rows


def write_once(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    """Write the table, or check that the existing one holds exactly these rows.

    Raises:
        ValueError: If the table exists with other rows.
    """
    expected = [{column: str(row[column]) for column in columns} for row in rows]
    if path.exists():
        if read_rows(path, columns) != expected:
            raise ValueError(f"{path} exists with other rows; it is never replaced")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(expected)
