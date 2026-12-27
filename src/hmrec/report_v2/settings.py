"""The declared texts, numbers, sources and figures (configs/v2/final_report.yaml; v2-s7-m2, m3).

    texts      each text that shows the numbers: its source text, and the file written from it
    sources    each committed file that a number comes from: its short name, its path, what it holds
    names      lists that several numbers go through: the test weeks, the channels, ...
    numbers    every number once. An entry with `each` stands for one number per item of its lists
    series     rows of a table that a figure draws one by one, for example the tasks of a run
    figures    each figure, those of the report first and in its order: its title (the finding) and
               its words. A text numbers its figures itself, in the order in which it shows them

In an entry with `each`, {week} is the item's own name, which makes the key, and {week.row} a field
of the item, for example the text of a table's cell. A list of plain texts has the one field `row`,
the text itself.
"""

import itertools
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import check_keys, get_int, get_str, load_yaml
from hmrec.report_v2.tables import TAKES

CONFIG = "v2/final_report.yaml"
KEY = re.compile(r"[a-z][a-z0-9_]*")
FIELD = re.compile(r"\{([a-z_]+)(?:\.([a-z_]+))?\}")
# The fields of a number's entry, beside what it is (`what`, `kind`) and `each`.
FROM_TABLE = ("source", "rows", "column", "over", "take", "find")
FROM_DOCUMENT = ("source", "at", "take", "find")
FROM_CURVE = ("source", "rows", "column", "along", "place")
FROM_FORMULA = ("formula",)

# One item of a list: its fields, for example {"row": "T1", "words": "the first test week"}.
Item = Mapping[str, str]


@dataclass(frozen=True)
class TextSpec:
    """One text that shows numbers and figures of the config.

    Attributes:
        name: Its short name, for example "report". The table of the numbers uses it.
        source: The text with a placeholder for every number, by its path from the root. Its links
            are written as seen from there.
        file: The file that is written from it, by its path from the root.
    """

    name: str
    source: str
    file: str


@dataclass(frozen=True)
class Source:
    """One committed file that numbers come from, or several tables of one form.

    Attributes:
        file: Its path from the root. A * in it stands for the part that differs between several.
        holds: What it holds, in words.
        files: How many files that are.
    """

    file: str
    holds: str
    files: int = 1


@dataclass(frozen=True)
class NumberSpec:
    """Where one number comes from.

    Attributes:
        key: Its name in the text, {{key}}, and in formulas.
        what: What it is, in words.
        kind: How it is written (hmrec.report_v2.formats.KINDS).
        source: The short name of its source; "" for a derived number.
        rows: For a table: column -> the texts allowed in it.
        column: For a table: the column of the value.
        over: For take "ratio": the column whose sum divides.
        along: For a table whose rows are points of a curve: the column that says where a point is.
        place: The key of the number that says where on the curve to read, between two rows.
        at: For a document: the path to the value.
        take: What is made of the cells found (hmrec.report_v2.tables.TAKES).
        find: For a value written in words: a regular expression whose one group is the number.
        formula: For a derived number: arithmetic over other keys.
    """

    key: str
    what: str
    kind: str
    source: str = ""
    rows: Mapping[str, tuple[str, ...]] | None = None
    column: str = ""
    over: str = ""
    along: str = ""
    place: str = ""
    at: str = ""
    take: str = "value"
    find: str = ""
    formula: str = ""


@dataclass(frozen=True)
class SeriesSpec:
    """Rows of a committed table that a figure draws one by one.

    Attributes:
        name: Its name in the drawing code.
        what: What one row is, in words.
        source: The short name of its table.
        rows: Column -> the texts allowed in it.
        columns: The columns that the figure uses.
    """

    name: str
    what: str
    source: str
    rows: Mapping[str, tuple[str, ...]]
    columns: tuple[str, ...]


@dataclass(frozen=True)
class FigureSpec:
    """One figure. Numbers stand in its words as {{key}}.

    Attributes:
        name: Its name in the text, {{figure:name}}, and of its file.
        title: Its finding, drawn above it.
        note: What a reader must know to read it, drawn below it: the picture also stands alone.
        caption: What it shows, below it in a text.
        alt: What it shows, for a reader who cannot see it.
    """

    name: str
    title: str
    note: str
    caption: str
    alt: str


@dataclass(frozen=True)
class ReportSettings:
    """configs/v2/final_report.yaml.

    Attributes:
        texts: Short name -> text.
        sources: Short name -> source.
        names: List -> item -> its fields.
        numbers: Every number, in the config's order.
        series: The rows that figures draw one by one.
        figures: Every figure, those of the report first and in its order.
    """

    texts: Mapping[str, TextSpec]
    sources: Mapping[str, Source]
    names: Mapping[str, Mapping[str, Item]]
    numbers: tuple[NumberSpec, ...]
    series: tuple[SeriesSpec, ...]
    figures: tuple[FigureSpec, ...]


def load_report_settings(configs_dir: Path) -> ReportSettings:
    """Read and check configs/v2/final_report.yaml."""
    return parse_report_settings(load_yaml(configs_dir / CONFIG))


def parse_report_settings(raw: Mapping[str, Any]) -> ReportSettings:
    """Check the config and write out every entry with `each`.

    Raises:
        ValueError: If a field is missing or unknown, a key is used twice, or a source is not there.
    """
    check_keys(raw, {"texts", "sources", "names", "numbers", "series", "figures"}, CONFIG)
    texts = {name: _text(name, entry) for name, entry in raw["texts"].items()}
    sources = {name: _source(name, entry) for name, entry in raw["sources"].items()}
    names = {name: _items(entry) for name, entry in raw["names"].items()}
    numbers = [spec for key, entry in raw["numbers"].items()
               for spec in _number_specs(str(key), entry, names)]  # fmt: skip
    keys = [spec.key for spec in numbers]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"numbers declared twice: {repeated}")
    series = tuple(_series(name, entry) for name, entry in raw["series"].items())
    unknown = sorted({spec.source for spec in (*numbers, *series)} - {"", *sources})
    if unknown:
        raise ValueError(f"numbers or series name sources that are not declared: {unknown}")
    figures = tuple(_figure(name, entry) for name, entry in raw["figures"].items())
    return ReportSettings(texts, sources, names, tuple(numbers), series, figures)


def _text(name: str, raw: Mapping[str, Any]) -> TextSpec:
    """One entry of `texts`."""
    where = f"texts.{name}"
    check_keys(raw, {"source", "file"}, where)
    return TextSpec(name, get_str(raw, "source", where), get_str(raw, "file", where))


def _source(name: str, raw: Mapping[str, Any]) -> Source:
    """One entry of `sources`."""
    where = f"sources.{name}"
    check_keys(raw, {"file", "holds"} | (raw.keys() & {"files"}), where)
    files = get_int(raw, "files", where) if "files" in raw else 1
    return Source(get_str(raw, "file", where), get_str(raw, "holds", where), files)


def _items(raw: Any) -> Mapping[str, Item]:
    """One list of `names`: plain texts, item -> text, or item -> its fields."""
    if isinstance(raw, list):
        return {str(item): {"row": str(item)} for item in raw}
    return {str(item): _item_fields(fields) for item, fields in raw.items()}


def _item_fields(raw: Any) -> Item:
    """The fields of one item: a mapping, or one text that is its `row`."""
    if isinstance(raw, Mapping):
        return {str(field): str(value) for field, value in raw.items()}
    return {"row": str(raw)}


def _number_specs(
    key: str, raw: Mapping[str, Any], names: Mapping[str, Mapping[str, Item]]
) -> Iterator[NumberSpec]:
    """The numbers of one entry: one, or with `each` one per combination of the items."""
    lists = {name: names[each] if isinstance(each, str) else _items(each)
             for name, each in raw.get("each", {}).items()}  # fmt: skip
    entry = {field: value for field, value in raw.items() if field != "each"}
    for chosen in itertools.product(*(items.items() for items in lists.values())):
        fields = dict(zip(lists, chosen, strict=True))
        yield _number_spec(_filled(key, fields), _filled_all(entry, fields))


def _filled(text: str, chosen: Mapping[str, tuple[str, Item]]) -> str:
    """A text with {week} and {week.row} replaced for the items chosen."""

    def replaced(found: re.Match[str]) -> str:
        name, field = found.group(1), found.group(2)
        if name not in chosen:
            raise ValueError(f"{text!r}: {{{name}}} is not in `each`")
        item, fields = chosen[name]
        return fields[field] if field else item

    return FIELD.sub(replaced, text)


def _filled_all(value: Any, chosen: Mapping[str, tuple[str, Item]]) -> Any:
    """The same for every text inside a value of the config; other values become text."""
    if isinstance(value, Mapping):
        return {str(name): _filled_all(inner, chosen) for name, inner in value.items()}
    if isinstance(value, list):
        return [_filled_all(inner, chosen) for inner in value]
    return _filled(str(value), chosen)


def _number_spec(key: str, raw: Mapping[str, Any]) -> NumberSpec:
    """One number, its fields checked against the four ways to declare it."""
    where = f"numbers.{key}"
    if KEY.fullmatch(key) is None:
        raise ValueError(f"{where}: a key is made of a-z, 0-9 and _")
    given = set(raw) - {"what", "kind"}
    for allowed, needed in ((FROM_FORMULA, {"formula"}), (FROM_DOCUMENT, {"source", "at"}),
                            (FROM_CURVE, set(FROM_CURVE)),
                            (FROM_TABLE, {"source", "rows"})):  # fmt: skip
        if needed <= given <= set(allowed):
            break
    else:
        raise ValueError(
            f"{where}: {sorted(given)} is neither a formula, a path nor a table's cell, nor a"
            " place on a curve"
        )
    if raw.get("take", "value") not in TAKES:
        raise ValueError(f"{where}: take is one of {TAKES}, not {raw['take']!r}")
    rows = {column: _allowed(texts) for column, texts in raw.get("rows", {}).items()}
    plain = {field: str(raw[field]) for field in given - {"rows"}}
    return NumberSpec(key=key, what=get_str(raw, "what", where), kind=get_str(raw, "kind", where),
                      rows=rows if "rows" in raw else None, **plain)  # fmt: skip


def _allowed(texts: str | Sequence[str]) -> tuple[str, ...]:
    """The texts one condition allows: one, or a list."""
    return (texts,) if isinstance(texts, str) else tuple(texts)


def _series(name: str, raw: Mapping[str, Any]) -> SeriesSpec:
    """One entry of `series`."""
    where = f"series.{name}"
    check_keys(raw, {"what", "source", "rows", "columns"}, where)
    rows = {column: _allowed(texts) for column, texts in raw["rows"].items()}
    return SeriesSpec(name, get_str(raw, "what", where), get_str(raw, "source", where), rows,
                      tuple(raw["columns"]))  # fmt: skip


def _figure(name: str, raw: Mapping[str, Any]) -> FigureSpec:
    """One entry of `figures`; each text in one line, however the config breaks it."""
    where = f"figures.{name}"
    texts = ("title", "note", "caption", "alt")
    check_keys(raw, set(texts), where)
    return FigureSpec(name, *(" ".join(get_str(raw, field, where).split()) for field in texts))
