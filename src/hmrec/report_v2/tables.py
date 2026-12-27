"""Reading one value from a committed table, lock or config (v2-s7-m2).

A number of the report names its source in configs/v2/final_report.yaml in one of three ways:

    a table (.csv)            rows: {week: T1, name: blend}, column: value, take: value
    a curve in a table        rows: {}, column: recall, along: candidates, place: <another number>
    a document (.yaml, .json) at: measured.lightgbm.spread.relative, take: value

`take` says what is made of the cells that are found: the one value, or their sum, mean, min, max,
count, or ratio (the sum of `column` over the sum of `over`: a mean over customers, from sums).
A value that does not exist, or that is not the only one where one is asked for, is an error.

Tables of one form that lie in several files, for example the jobs.csv of every milestone, are read
as one: the file's name then holds a *, and the column FILE_COLUMN says which file a row is from.
"""

import csv
import json
import re
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import yaml

Row = Mapping[str, str]
ANY = "*"
FILE_COLUMN = "_file"
# One step of a path into a document: a name, then any number of [2] or [depth=800].
STEP = re.compile(r"([^.\[\]]+)((?:\[[^\]]*\])*)(?:\.|$)")
SELECTOR = re.compile(r"\[([^\]]*)\]")
AGGREGATES: Mapping[str, Callable[[Sequence[float]], float]] = {
    "sum": sum,
    "mean": fmean,
    "min": min,
    "max": max,
}
TAKES = ("value", "count", "ratio", *AGGREGATES)


class SourceFiles:
    """The committed files of one repository, each read once."""

    def __init__(self, root: Path) -> None:
        """Read files below `root`, the root of the repository."""
        self._root = root
        self._tables: dict[str, list[dict[str, str]]] = {}
        self._documents: dict[str, Any] = {}

    def table(self, file: str, files: int = 1) -> list[dict[str, str]]:
        """The rows of a table, each a dict of column -> text, in the file's order.

        Args:
            file: The path of a .csv file from the root; with a * the paths of several.
            files: How many files that must be, so that a new one is never read unnoticed.
        """
        if file not in self._tables:
            paths = self.paths(file)
            if len(paths) != files:
                raise ValueError(f"{len(paths)} files are {file}, and {files} are declared")
            self._tables[file] = (_rows_of(paths[0]) if ANY not in file
                                  else _rows_of_all(paths, self._root))  # fmt: skip
        return self._tables[file]

    def paths(self, file: str) -> list[Path]:
        """The file, or with a * the files, that a source names, by their names."""
        return sorted(self._root.glob(file)) if ANY in file else [self._root / file]

    def document(self, file: str) -> Any:
        """The content of a .yaml or .json file."""
        if file not in self._documents:
            text = (self._root / file).read_text(encoding="utf-8")
            read = json.loads if file.endswith(".json") else yaml.safe_load
            self._documents[file] = read(text)
        return self._documents[file]


def _rows_of(path: Path) -> list[dict[str, str]]:
    """The rows of one .csv file."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _rows_of_all(paths: Sequence[Path], root: Path) -> list[dict[str, str]]:
    """The rows of several .csv files; a column that a file does not have is empty there."""
    rows = [{**row, FILE_COLUMN: path.relative_to(root).as_posix()}
            for path in paths for row in _rows_of(path)]  # fmt: skip
    every_column = dict.fromkeys((column for row in rows for column in row), "")
    return [{**every_column, **row} for row in rows]


def matching_rows(table: Sequence[Row], conditions: Mapping[str, Sequence[str]]) -> list[Row]:
    """The rows of a table that meet every condition.

    Args:
        table: One dict per row, column -> text.
        conditions: Column -> the texts that are allowed in it. One that ends with * allows every
            text that begins like it.

    Raises:
        ValueError: If the table is empty, has no such column, or no row matches.
    """
    if not table:
        raise ValueError("the table has no rows")
    unknown = [column for column in conditions if column not in table[0]]
    if unknown:
        raise ValueError(f"no column {unknown}; the columns are {list(table[0])}")
    found = [row for row in table
             if all(_is_allowed(row[column], allowed)
                    for column, allowed in conditions.items())]  # fmt: skip
    if not found:
        raise ValueError(f"no row matches {dict(conditions)}")
    return found


def _is_allowed(text: str, allowed: Sequence[str]) -> bool:
    """Whether a cell's text is one of those allowed."""
    return any(
        text.startswith(one.removesuffix(ANY)) if one.endswith(ANY) else text == one
        for one in allowed
    )


def number_inside(text: str, pattern: str) -> str:
    """The part of a cell's text that the one group of a regular expression names.

    For a table that writes a result in words, for example "1312847 of 1371980 identical in order".
    """
    found = re.search(pattern, text)
    if found is None:
        raise ValueError(f"{pattern!r} is not in {text!r}")
    return found.group(1)


def taken(rows: Sequence[Row], take: str, column: str, over: str) -> float | str:
    """What a number takes from the rows it found.

    Args:
        rows: The rows, at least one.
        take: "value" (of the only row), "count", "ratio", or one of AGGREGATES.
        column: The column of the values; not needed for "count".
        over: For "ratio" the column whose sum divides; otherwise "".

    Returns:
        For "value" the text of the cell, as the table writes it; otherwise a float.
    """
    if take == "count":
        return float(len(rows))
    if column not in rows[0] or (over and over not in rows[0]):
        raise ValueError(f"no column {column!r} or {over!r}; the columns are {list(rows[0])}")
    if take == "value":
        texts = [row[column] for row in rows]
        if len(texts) != 1:
            raise ValueError(f"{len(texts)} rows match where one value is asked for")
        return texts[0]
    if take == "ratio":
        return _floats(rows, column, sum) / _floats(rows, over, sum)
    return _floats(rows, column, AGGREGATES[take])


def on_the_line(rows: Sequence[Row], column: str, along: str, place: float) -> float:
    """The value of a column at a place between two rows of a curve, on a straight line.

    Args:
        rows: The rows of the curve, in any order.
        column: The column of the value.
        along: The column that says where on the curve a row stands.
        place: Where to read, in the unit of `along`.

    Raises:
        ValueError: If a column is not there, two rows stand at one place, or `place` lies outside
            the curve: nothing is read beyond its ends.
    """
    if not {column, along} <= set(rows[0]):
        raise ValueError(f"no column {column!r} or {along!r}; the columns are {list(rows[0])}")
    points = sorted((float(row[along]), float(row[column])) for row in rows)
    places = [at for at, _ in points]
    if len(set(places)) != len(places):
        raise ValueError(f"two rows have the same {along}")
    if len(places) == 1 or not places[0] <= place <= places[-1]:
        raise ValueError(f"{along} = {place} lies outside the curve, {places[0]} to {places[-1]}")
    after = max(bisect_left(places, place), 1)
    (low, first), (high, second) = points[after - 1], points[after]
    return first + (second - first) * (place - low) / (high - low)


def value_at(document: Any, path: str, take: str) -> float | str:
    """The value at a path into a document, for example "depths[budget=800].union_recall".

    Args:
        document: The content of a .yaml or .json file.
        path: Names with dots between them. [2] takes an item of a list by its position,
            [budget=800] the only item whose `budget` is 800. An empty path is the document.
        take: "value"; "count" for the length of a list or mapping, or, for a path that ends with
            [group=f1], for how many items have that; or one of AGGREGATES for a list of numbers.

    Returns:
        For "value" the value as text; otherwise a float.
    """
    if take == "count" and path.endswith("]") and "=" in path[path.rindex("[") :]:
        cut = path.rindex("[")
        return float(len(_items_with(_found(document, path[:cut]), path[cut + 1 : -1], path)))
    found = _found(document, path)
    if take == "count":
        return float(len(found))
    if take in AGGREGATES:
        return float(AGGREGATES[take]([float(item) for item in found]))
    if isinstance(found, Mapping | list) or found is None:
        raise ValueError(f"{path!r} holds {type(found).__name__}, not one value")
    return str(found)


def _found(document: Any, path: str) -> Any:
    """What stands at a path into a document."""
    found = document
    for name, selectors in _steps(path):
        if not isinstance(found, Mapping) or name not in found:
            raise ValueError(f"{path!r}: no {name!r} there")
        found = found[name]
        for selector in SELECTOR.findall(selectors):
            found = _item(found, selector, path)
    return found


def _floats(rows: Sequence[Row], column: str, make: Callable[[Sequence[float]], float]) -> float:
    """An aggregate of one column. An empty cell is an error: float("") raises."""
    return float(make([float(row[column]) for row in rows]))


def _steps(path: str) -> list[tuple[str, str]]:
    """A path as (name, its selectors), checked to be read to its end."""
    steps = STEP.findall(path)
    if ".".join(name + selectors for name, selectors in steps) != path:
        raise ValueError(f"not a path into a document: {path!r}")
    return steps


def _item(found: Any, selector: str, path: str) -> Any:
    """The only item of a list that one selector names."""
    items = _items_with(found, selector, path)
    if len(items) != 1:
        raise ValueError(f"{path!r}: {len(items)} items have {selector}")
    return items[0]


def _items_with(found: Any, selector: str, path: str) -> list[Any]:
    """The items of a list that one selector names: one by its position, or all with a value."""
    if not isinstance(found, list):
        raise ValueError(f"{path!r}: [{selector}] asks for an item of what is no list")
    if "=" not in selector:
        return [found[int(selector)]]
    name, _, wanted = selector.partition("=")
    return [item for item in found if str(item.get(name)) == wanted]
