"""What each figure was drawn from, and whether it still holds (v2-s7-m2).

A figure is a file that no test can read. So the drawing writes down everything it used:

    figures/figure_inputs.csv   one row per number, word, list, series, title and note that a
                                figure asked for
    figures/figures.csv         one row per figure: its file's sha256 and size, the sha256 of the
                                code that drew it, and the version of matplotlib

A test then finds a figure that no longer fits without drawing it again: a number changed, a title
changed, the drawing code changed, or the file is another one.
"""

import hashlib
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.report_v2.numbers import Number
from hmrec.report_v2.series import series_sha256
from hmrec.report_v2.settings import FigureSpec, Item
from hmrec.report_v2.tables import Row
from hmrec.report_v2.text import fill

INPUT_COLUMNS = ("figure", "what", "name", "text", "value")
FIGURE_COLUMNS = ("figure", "file", "width_px", "height_px", "inputs", "sha256", "code_sha256",
                  "matplotlib")  # fmt: skip
NUMBER, WORD, LIST, SERIES = "number", "word", "list", "series"
TITLE, NOTE = "title", "note"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class Material:
    """What the figures are drawn from.

    Attributes:
        numbers: Key -> number.
        names: The lists of the config: list -> item -> its fields.
        series: Name -> the rows of a committed table that a figure draws one by one.
    """

    numbers: Mapping[str, Number]
    names: Mapping[str, Mapping[str, Item]]
    series: Mapping[str, Sequence[Row]]


class FigureInputs:
    """Hands a figure its numbers and words, and writes down each one it takes."""

    def __init__(self, figure: FigureSpec, material: Material) -> None:
        """Hand out what one figure may use."""
        self._figure = figure
        self._material = material
        self._taken: dict[tuple[str, str], tuple[str, str]] = {}

    @property
    def title(self) -> str:
        """The figure's title, with its numbers filled in."""
        return self._take(TITLE, TITLE)[0]

    @property
    def note(self) -> str:
        """The note below the figure, with its numbers filled in."""
        return self._take(NOTE, NOTE)[0]

    def shown(self, key: str) -> str:
        """A number as the report writes it."""
        return self._take(NUMBER, key)[0]

    def value(self, key: str) -> float:
        """A number at full precision, to place a mark by."""
        return float(self._take(NUMBER, key)[1])

    def items(self, name: str) -> tuple[str, ...]:
        """The items of a list of the config, in its order."""
        return tuple(self._take(LIST, name)[0].split())

    def word(self, name: str, item: str, field: str) -> str:
        """One field of an item, for example the plain name of a channel."""
        return self._take(WORD, f"{name}.{item}.{field}")[0]

    def series(self, name: str) -> Sequence[Row]:
        """The rows of a series, in the order of their table."""
        self._take(SERIES, name)
        return self._material.series[name]

    def rows(self) -> list[dict[str, str]]:
        """Everything the figure took, in the order it asked: dicts with the keys INPUT_COLUMNS."""
        return [
            {"figure": self._figure.name, "what": what, "name": name, "text": text, "value": value}
            for (what, name), (text, value) in self._taken.items()
        ]

    def _take(self, what: str, name: str) -> tuple[str, str]:
        """(text, value) of one input, written down."""
        if (what, name) not in self._taken:
            self._taken[(what, name)] = current_input(self._figure, what, name, self._material)
        return self._taken[(what, name)]


def current_input(figure: FigureSpec, what: str, name: str, material: Material) -> tuple[str, str]:
    """(text, value) that one input of a figure has now.

    The value of a number is written at full precision, that of a series is the sha256 of its
    cells, and that of a word is "".
    """
    if what == NUMBER:
        value = material.numbers[name].value
        return material.numbers[name].shown, value if isinstance(value, str) else repr(value)
    if what == SERIES:
        rows = material.series[name]
        return f"{len(rows)} rows", series_sha256(rows)
    if what in (TITLE, NOTE):
        return fill(figure.title if what == TITLE else figure.note, material.numbers), ""
    if what == LIST:
        return " ".join(material.names[name]), ""
    list_name, item, field = name.split(".")
    return material.names[list_name][item][field], ""


def outdated_inputs(
    rows: Iterable[Mapping[str, str]], figures: Sequence[FigureSpec], material: Material
) -> list[str]:
    """What changed since a figure was drawn, in words; empty if every figure still holds."""
    by_name = {figure.name: figure for figure in figures}
    changed: list[str] = []
    for row in rows:
        where = f"{row['figure']}: {row['what']} {row['name']}"
        try:
            now = current_input(by_name[row["figure"]], row["what"], row["name"], material)
        except KeyError:
            changed.append(f"{where} is not there any more")
            continue
        if now != (row["text"], row["value"]):
            changed.append(f"{where} was drawn as {row['text']!r} and is {now[0]!r} now")
    return changed


def different_files(
    drawn: Iterable[Mapping[str, str]], committed: Iterable[Mapping[str, str]]
) -> list[str]:
    """The figures whose file, drawn again, is not the committed one, byte by byte.

    Args:
        drawn: The rows of the figures drawn now, with the keys FIGURE_COLUMNS.
        committed: The rows of figures.csv.
    """
    known = {row["figure"]: row["sha256"] for row in committed}
    return [row["figure"] for row in drawn if known.get(row["figure"]) != row["sha256"]]


def numbers_drawn(rows: Iterable[Mapping[str, str]]) -> dict[str, list[str]]:
    """Figure -> the keys of the numbers it was drawn from."""
    drawn: dict[str, list[str]] = {}
    for row in rows:
        if row["what"] == NUMBER:
            drawn.setdefault(row["figure"], []).append(row["name"])
    return drawn


def file_sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha256(paths: Iterable[Path]) -> str:
    """One sha256 over the content of several code files, in the order given."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) in pixels, from the first bytes of a .png file."""
    head = path.read_bytes()[:24]
    if head[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path.name} is no PNG file")
    width, height = struct.unpack(">II", head[16:24])
    return width, height
