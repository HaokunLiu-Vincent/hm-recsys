"""hmrec.ranking.records.write_once: a table is written once, and a job started again checks it."""

from pathlib import Path

import pytest

from hmrec.ranking.records import write_once

COLUMNS = ("week", "value")


def test_a_table_is_written_once_and_checked_when_found(tmp_path: Path) -> None:
    path = tmp_path / "results" / "table.csv"
    rows = [{"week": "V1", "value": "0.5"}]
    write_once(path, COLUMNS, rows)
    write_once(path, COLUMNS, rows)
    with pytest.raises(ValueError, match="other rows"):
        write_once(path, COLUMNS, [{"week": "V1", "value": "0.6"}])
