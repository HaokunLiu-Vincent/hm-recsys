"""The columns of the pre-ranking table (v2-s3-m0; docs/proposal.md §5.7).

configs/v2/preranking_columns.yaml lists every column with its group, dtype and definition, in
the order of the table's parts. Every part is checked against it before it is written
(check_table_frame), so a column cannot be added, dropped, renamed or retyped by accident.

The samples hold the table's columns and three more (SAMPLE_COLUMNS): the label, the position
of a negative in the query's drawn order, and the query's positives.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

GROUPS = ("key", "base", "g1", "g2", "g3", "g4")
DTYPES: dict[str, type[pl.DataType]] = {
    "int32": pl.Int32, "int16": pl.Int16, "int8": pl.Int8, "float32": pl.Float32,
}  # fmt: skip
QUERY_ID, ARTICLE_IDX, DEPTH = "query_id", "article_idx", "depth"
KEY_COLUMNS = (QUERY_ID, ARTICLE_IDX, DEPTH)
LABEL, DRAW, POSITIVES = "label", "draw", "query_positives"
# label: 1 for a pair bought in the week, else 0. draw: a negative's position in the query's
# drawn order (0, 1, ...), -1 for a positive. query_positives: the query's positives.
SAMPLE_COLUMNS: dict[str, pl.DataType] = {LABEL: pl.Int8(), DRAW: pl.Int32(), POSITIVES: pl.Int16()}


@dataclass(frozen=True)
class ColumnSpec:
    """One column: its name, group, dtype name, whether v1 defines it, and its definition."""

    name: str
    group: str
    dtype: str
    v1: bool
    definition: str


@dataclass(frozen=True)
class TableColumns:
    """Every column of the table, in order."""

    specs: tuple[ColumnSpec, ...]

    @property
    def names(self) -> tuple[str, ...]:
        """The column names, in order."""
        return tuple(spec.name for spec in self.specs)

    def of_groups(self, groups: Sequence[str]) -> tuple[str, ...]:
        """The names of the columns of the given groups (keys excluded), in table order."""
        return tuple(spec.name for spec in self.specs if spec.group in groups)

    def schema(self) -> pl.Schema:
        """Column -> polars dtype, in order."""
        return pl.Schema({spec.name: DTYPES[spec.dtype]() for spec in self.specs})

    def sample_schema(self) -> pl.Schema:
        """The samples' columns: the table's, then label, draw and query_positives."""
        return pl.Schema({**dict(self.schema()), **SAMPLE_COLUMNS})


def load_table_columns(path: Path) -> TableColumns:
    """Read configs/v2/preranking_columns.yaml.

    Raises:
        ValueError: If a name repeats, a group or dtype is unknown, or the first three columns
            are not the keys query_id, article_idx and depth.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["columns"]
    specs = tuple(
        ColumnSpec(str(item["name"]), str(item["group"]), str(item["dtype"]), bool(item["v1"]),
                   " ".join(str(item["definition"]).split()))
        for item in raw
    )  # fmt: skip
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("a column name repeats in the table's columns")
    unknown = [spec.name for spec in specs if spec.group not in GROUPS or spec.dtype not in DTYPES]
    if unknown:
        raise ValueError(f"unknown group or dtype of {unknown}")
    if tuple(names[:3]) != KEY_COLUMNS or any(s.group == "key" for s in specs[3:]):
        raise ValueError(f"the table starts with the keys {KEY_COLUMNS} and has no other key")
    return TableColumns(specs)


def check_frame(frame: pl.DataFrame, schema: pl.Schema, label: str) -> None:
    """Fail unless `frame` has exactly the schema's columns, in order, with its dtypes.

    Raises:
        ValueError: On any difference (the first ones are named).
    """
    expected = list(schema.items())
    found = list(frame.schema.items())
    if found != expected:
        wrong = [pair for pair in zip(found, expected, strict=False) if pair[0] != pair[1]]
        raise ValueError(f"{label}: columns differ from the committed list: {wrong[:3]}")


def check_table_frame(frame: pl.DataFrame, columns: TableColumns) -> None:
    """Fail unless a part of the table has the committed columns, and one row per pair.

    Raises:
        ValueError: If the columns differ, a key is null, or a (query_id, article_idx) repeats.
    """
    check_frame(frame, columns.schema(), "a part of the table")
    if frame.select(pl.col(list(KEY_COLUMNS)).null_count()).sum_horizontal().item() > 0:
        raise ValueError("a key of the table is null")
    if frame.select(QUERY_ID, ARTICLE_IDX).is_duplicated().any():
        raise ValueError("a (query_id, article_idx) repeats in a part of the table")
