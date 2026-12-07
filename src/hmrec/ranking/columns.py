"""The columns of the ranker's wide table (v2-s4-m0; docs/proposal.md §5.10).

configs/v2/ranking_columns.yaml lists every column with its group, dtype, source and definition,
in the order of the table's parts (the user's decision 5 of 2026-12-07). Every part is checked
against it before it is written (check_wide_frame), so a column cannot be added, dropped,
renamed or retyped by accident.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from hmrec.preranking.columns import DTYPES, check_frame

GROUPS = ("key", "f0", "f1", "f2", "f3")
SOURCES = ("panel", "prerank_table", "v1_code", "r1_code", "r8_code", "r10_code")
QUERY_ID, ARTICLE_IDX = "query_id", "article_idx"
KEYS = (QUERY_ID, ARTICLE_IDX)


@dataclass(frozen=True)
class WideColumn:
    """One column: name, group, dtype name, categorical, source, and whether v1 defines it."""

    name: str
    group: str
    dtype: str
    categorical: bool
    source: str
    v1: bool


@dataclass(frozen=True)
class WideColumns:
    """Every column of the wide table, in order."""

    specs: tuple[WideColumn, ...]

    @property
    def names(self) -> tuple[str, ...]:
        """The column names, in order (the two keys first)."""
        return tuple(spec.name for spec in self.specs)

    def of_groups(self, groups: Sequence[str]) -> tuple[str, ...]:
        """The names of the features of the given groups (keys excluded), in table order."""
        return tuple(spec.name for spec in self.specs if spec.group in groups)

    def of_source(self, source: str) -> tuple[str, ...]:
        """The names of the columns of one source, in table order."""
        return tuple(spec.name for spec in self.specs if spec.source == source)

    def categorical(self, groups: Sequence[str]) -> tuple[str, ...]:
        """The categorical features of the given groups, in table order."""
        return tuple(spec.name for spec in self.specs if spec.group in groups and spec.categorical)

    def schema(self) -> pl.Schema:
        """Column -> polars dtype, in order."""
        return pl.Schema({spec.name: DTYPES[spec.dtype]() for spec in self.specs})


def load_wide_columns(path: Path) -> WideColumns:
    """Read configs/v2/ranking_columns.yaml.

    Raises:
        ValueError: If a name repeats, a group, dtype or source is unknown, or the first two
            columns are not the keys query_id and article_idx.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["columns"]
    specs = tuple(
        WideColumn(str(item["name"]), str(item["group"]), str(item["dtype"]),
                   bool(item["categorical"]), str(item["source"]), bool(item["v1"]))
        for item in raw
    )  # fmt: skip
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("a column name repeats in the wide table's columns")
    unknown = [spec.name for spec in specs
               if spec.group not in GROUPS or spec.dtype not in DTYPES
               or spec.source not in SOURCES]  # fmt: skip
    if unknown:
        raise ValueError(f"unknown group, dtype or source of {unknown}")
    if tuple(names[:2]) != KEYS or any(spec.group == "key" for spec in specs[2:]):
        raise ValueError(f"the wide table starts with the keys {KEYS} and has no other key")
    return WideColumns(specs)


def check_wide_frame(frame: pl.DataFrame, columns: WideColumns) -> None:
    """Fail unless a part has the committed columns, no null, and one row per pair.

    Missing numbers are NaN and missing categories code 0, never null (v1's rule).

    Raises:
        ValueError: If the columns differ, a value is null, or a (query_id, article_idx) repeats.
    """
    check_frame(frame, columns.schema(), "a part of the wide table")
    with_null = [name for name in frame.columns if frame[name].null_count() > 0]
    if with_null:
        raise ValueError(f"null values in the wide table's columns {with_null}")
    if frame.select(*KEYS).is_duplicated().any():
        raise ValueError("a (query_id, article_idx) repeats in a part of the wide table")
