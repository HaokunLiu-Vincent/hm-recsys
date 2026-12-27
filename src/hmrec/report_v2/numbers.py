"""Every declared number, computed from its source (v2-s7-m2).

A number is the cell of a committed table, a place on a curve between two rows of one, or a formula
over other numbers. This module computes them all at full precision and writes each in the form of
its kind; nothing is rounded before that.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from hmrec.report_v2.formats import TEXT_KINDS, shown
from hmrec.report_v2.formula import evaluate, keys_in
from hmrec.report_v2.settings import NumberSpec, Source
from hmrec.report_v2.tables import (
    SourceFiles,
    matching_rows,
    number_inside,
    on_the_line,
    taken,
    value_at,
)

# The columns of docs/v2/final_report_v2.numbers.csv.
COLUMNS = ("key", "shown", "value", "kind", "what", "file", "taken", "used_in")


@dataclass(frozen=True)
class Number:
    """One number, as every text shows it.

    Attributes:
        key: Its name in the texts.
        shown: The number as a text writes it.
        value: Its value at full precision, or the text of a kind that is no number.
        kind: Its kind.
        what: What it is, in words.
        files: The committed files it rests on; for a derived number those of all its parts.
        taken: Where in the file it is, or its formula.
    """

    key: str
    shown: str
    value: float | str
    kind: str
    what: str
    files: tuple[str, ...]
    taken: str


def compute_numbers(
    specs: Sequence[NumberSpec], sources: Mapping[str, Source], files: SourceFiles
) -> dict[str, Number]:
    """Compute every declared number.

    Args:
        specs: The numbers, in any order: a formula may name a number that comes later.
        sources: Short name -> source.
        files: The reader of the committed files.

    Returns:
        Key -> number, in the order of `specs`.

    Raises:
        ValueError: If a value is not there, is not the only one, or a formula goes in a circle.
            The message names the number.
    """
    by_key = {spec.key: spec for spec in specs}
    done: dict[str, Number] = {}
    for spec in specs:
        _compute(spec, by_key, sources, files, done, open_keys=())
    return {spec.key: done[spec.key] for spec in specs}


def _compute(
    spec: NumberSpec,
    by_key: Mapping[str, NumberSpec],
    sources: Mapping[str, Source],
    files: SourceFiles,
    done: dict[str, Number],
    open_keys: tuple[str, ...],
) -> Number:
    """Compute one number, and first those that it is computed from."""
    if spec.key in done:
        return done[spec.key]
    if spec.key in open_keys:
        raise ValueError(f"formulas go in a circle: {' -> '.join([*open_keys, spec.key])}")
    try:
        unknown = [key for key in _parts_of(spec) if key not in by_key]
        if unknown:
            raise ValueError(f"no number is declared as {unknown}")
        parts = [_compute(by_key[key], by_key, sources, files, done, (*open_keys, spec.key))
                 for key in _parts_of(spec)]  # fmt: skip
        if spec.formula:
            read: float | str = evaluate(spec.formula, _floats(parts))
        else:
            read = _read(spec, sources[spec.source], files, _floats(parts))
        value = str(read) if spec.kind in TEXT_KINDS else float(read)
        own = (sources[spec.source].file,) if spec.source else ()
        rests_on = tuple(dict.fromkeys([*own, *(file for part in parts for file in part.files)]))
        text = shown(value, spec.kind)
    except (ValueError, KeyError, ZeroDivisionError) as error:
        raise ValueError(f"numbers.{spec.key}: {error}") from error
    done[spec.key] = Number(
        spec.key, text, value, spec.kind, spec.what, rests_on, _taken_words(spec)
    )
    return done[spec.key]


def _parts_of(spec: NumberSpec) -> tuple[str, ...]:
    """The keys of the numbers that a number is computed from: its formula's, or its place's."""
    if spec.formula:
        return keys_in(spec.formula)
    return (spec.place,) if spec.place else ()


def _read(
    spec: NumberSpec, source: Source, files: SourceFiles, parts: Mapping[str, float]
) -> float | str:
    """The value of a number that a committed file holds; `parts` holds its place on a curve."""
    if spec.rows is None:
        read = value_at(files.document(source.file), spec.at, spec.take)
    else:
        rows = matching_rows(files.table(source.file, source.files), spec.rows)
        if spec.place:
            return on_the_line(rows, spec.column, spec.along, parts[spec.place])
        read = taken(rows, spec.take, spec.column, spec.over)
    return number_inside(str(read), spec.find) if spec.find else read


def _floats(parts: Iterable[Number]) -> dict[str, float]:
    """The values of a formula's parts. A text among them is an error."""
    texts = [part.key for part in parts if isinstance(part.value, str)]
    if texts:
        raise ValueError(f"no numbers: {texts}")
    return {part.key: float(part.value) for part in parts}


def needed_for(shown_keys: Iterable[str], specs: Sequence[NumberSpec]) -> set[str]:
    """The numbers that are shown, and every number that they are computed from."""
    parts = {spec.key: _parts_of(spec) for spec in specs}
    needed: set[str] = set()
    to_follow = list(shown_keys)
    while to_follow:
        key = to_follow.pop()
        if key not in needed:
            needed.add(key)
            to_follow += parts[key]
    return needed


def _taken_words(spec: NumberSpec) -> str:
    """Where a number is in its file, in words a reader can follow by hand."""
    if spec.formula:
        return f"= {spec.formula}"
    found_by = f", found by {spec.find}" if spec.find else ""
    if spec.rows is None:
        return (spec.at if spec.take == "value" else f"{spec.take} of {spec.at}") + found_by
    where = ", ".join(f"{column}={'|'.join(texts)}" for column, texts in spec.rows.items())
    if spec.place:
        return (f"{spec.column} at {spec.along} = {spec.place}, on a straight line between two of"
                f" the rows where {where or 'any'}")  # fmt: skip
    if spec.take == "value":
        return f"{spec.column} where {where or 'the only row'}{found_by}"
    if spec.take == "count":
        return f"count of the rows where {where or 'any'}"
    if spec.take == "ratio":
        return f"sum of {spec.column} / sum of {spec.over} where {where or 'any'}"
    return f"{spec.take} of {spec.column} where {where or 'any'}"


def table_rows(
    numbers: Mapping[str, Number], used_in: Mapping[str, Sequence[str]]
) -> list[dict[str, str]]:
    """The table of the numbers: one row per number, in the config's order.

    Args:
        numbers: Key -> number.
        used_in: Key -> one entry per text that shows it, with its places there.

    Returns:
        Dicts with the keys COLUMNS. `value` is written so that reading it gives the same float.
    """
    return [
        {"key": number.key, "shown": number.shown,
         "value": number.value if isinstance(number.value, str) else repr(number.value),
         "kind": number.kind, "what": number.what, "file": " ".join(number.files),
         "taken": number.taken, "used_in": "; ".join(used_in.get(number.key, ()))}
        for number in numbers.values()
    ]  # fmt: skip
