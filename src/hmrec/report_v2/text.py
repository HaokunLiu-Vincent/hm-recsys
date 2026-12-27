"""A text with numbers: its placeholders, its check for typed numbers, its writing (v2-s7-m2, m3).

A source text, for example docs/v2/final_report_v2.source.md, is markdown with these placeholders:

    {{map_blend_test}}      a number, in the form of its kind
    {{see:test_weeks}}      "Figure 9": the figure's number in this text

and, each on a line of its own:

    {{figure:test_weeks}}   the picture with its caption
    {{describes: configs/v2/recall.lock.yaml, src/hmrec/recall/}}
                            the files that a section describes, as links; it may go over lines
    {{sources}}             the table of the sources: every file, and where its numbers are shown
    {{forms}}               the table of the forms: how each kind of number is written
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from hmrec.report_v2.formats import KINDS, WORDS
from hmrec.report_v2.links import moved, seen_from
from hmrec.report_v2.numbers import Number, needed_for
from hmrec.report_v2.settings import FigureSpec, NumberSpec, Source, TextSpec

NUMBER = re.compile(r"\{\{([a-z][a-z0-9_]*)\}\}")
FIGURE = re.compile(r"^\{\{figure:([a-z0-9_]+)\}\}$", flags=re.MULTILINE)
SEE = re.compile(r"\{\{see:([a-z0-9_]+)\}\}")
DESCRIBES = re.compile(r"^\{\{describes:([^}]+)\}\}$", flags=re.MULTILINE)
ANY_PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")
HEADING = re.compile(r"^## (?:(\d+)\. )?(.+)$", flags=re.MULTILINE)
HEAD = "before section 1"  # the lines above the first heading
FIGURES_FOLDER = "docs/v2/figures"  # from the root of the repository
# The files that a section describes, in the order of the columns of the table that closes it.
CODE, CONFIGS, LOCKS = "Code", "Configs", "Locks"
# The placeholders of the generated tables. They look like numbers, so no number has these names.
TABLES = ("sources", "forms")

# What holds a digit and is no number of a text: a name, or the place of something. Each is taken
# out before the text is searched for typed numbers.
NAMES_WITH_DIGITS = (
    r"^```.*?^```$",  # a block of commands
    r"`[^`\n]+`",  # a file, a column, a setting's name
    r"\]\([^)\s]+\)",  # the target of a link
    r"<!--.*?-->",  # a note to the writer
    r"^#{1,4} \d+(?:\.\d+)*\.? ",  # the number of a heading
    r"\b[Ss]ections? \d+(?:(?:, | and | to )\d+)*",
    r"\bper\s+hundred\b",  # the unit of a rate
    r"\(c\) \d{4}\b",  # the year of a copyright line
    r"§\d+(?:\.\d+)*",
    r"\bv2-s[1-7]-m[0-5]\b",  # the milestones; before v1 and v2, because they begin like them
    r"\bv[12]\b",  # the two versions of the project
    r"\b(?:MAP|Recall|AP)@(?:12|300|K)\b",
    r"\bTop-12\b",
    r"\bDCNv2\b",
    r"\bGRU4Rec\b",
    r"\bR(?:1[0-2]|[1-9])\b",  # the channels' names
    r"\b[DFVT][1-4]\b",  # the weeks' names
)
# A number typed by hand: a word with a digit, or a number written as a word. "one" to "three" are
# grammar as often as numbers ("two rankers", "one of them"), so they are left alone.
FIRST_CHECKED_WORD = "four"
TYPED = re.compile(
    rf"\S*\d\S*|\b(?:{'|'.join(WORDS[WORDS.index(FIRST_CHECKED_WORD) :])}|dozen|hundred|thousand"
    r"|million)s?\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TextParts:
    """What the placeholders of every source text are filled from.

    Attributes:
        numbers: Key -> number.
        specs: How each number is declared.
        figures: Name -> figure.
        sources: Short name -> source, in the order of the config.
        drawn_from: Figure -> the keys of the numbers it was drawn from.
    """

    numbers: Mapping[str, Number]
    specs: Sequence[NumberSpec]
    figures: Mapping[str, FigureSpec]
    sources: Mapping[str, Source]
    drawn_from: Mapping[str, Sequence[str]]


def numbers_in(text: str) -> tuple[str, ...]:
    """The keys of the numbers a text shows, each once, in their order."""
    return tuple(dict.fromkeys(key for key in NUMBER.findall(text) if key not in TABLES))


def typed_numbers(source_text: str) -> list[str]:
    """Every number of the source text that is typed by hand: no placeholder and no name.

    Such a number has no source, so a text may hold none.
    """
    text = ANY_PLACEHOLDER.sub(" ", source_text)
    for name in NAMES_WITH_DIGITS:
        text = re.sub(name, " ", text, flags=re.MULTILINE | re.DOTALL)
    return TYPED.findall(text)


def sections(source_text: str) -> list[tuple[str, str]]:
    """The parts of a text: (its name, its text).

    A part is named by its heading, for example "section 7". What stands above the first heading
    is "before section 1".
    """
    headings = list(HEADING.finditer(source_text))
    ends = [heading.start() for heading in headings] + [len(source_text)]
    parts = [(HEAD, source_text[: ends[0]])]
    for heading, end in zip(headings, ends[1:], strict=True):
        name = f"section {heading.group(1)}" if heading.group(1) else heading.group(2)
        parts.append((name, source_text[heading.end() : end]))
    return parts


def figures_in(source_text: str) -> tuple[str, ...]:
    """The figures that a text shows, in its order. Their places in it are their numbers."""
    return tuple(FIGURE.findall(source_text))


def described_files(source_text: str) -> dict[str, tuple[str, ...]]:
    """Section -> the files and folders that it says it describes, from the root."""
    return {name: tuple(path for found in DESCRIBES.findall(text) for path in _paths(found))
            for name, text in sections(source_text)}  # fmt: skip


def _paths(listed: str) -> list[str]:
    """The paths of one {{describes: ...}}."""
    return [path.strip() for path in listed.split(",") if path.strip()]


def places_of_numbers(source_text: str, parts: TextParts) -> dict[str, list[str]]:
    """Where a text shows each number: in its sections, and in its figures.

    A number in a figure's title, note or caption counts as shown by the figure.
    """
    places: dict[str, list[str]] = {}
    for heading, text in sections(source_text):
        for key in numbers_in(text):
            places.setdefault(key, []).append(heading)
    for position, name in enumerate(figures_in(source_text), start=1):
        figure = parts.figures[name]
        in_words = numbers_in(f"{figure.title} {figure.note} {figure.caption} {figure.alt}")
        for key in dict.fromkeys([*in_words, *parts.drawn_from.get(figure.name, ())]):
            places.setdefault(key, []).append(f"figure {position}")
    return places


def fill(text: str, numbers: Mapping[str, Number]) -> str:
    """A text with every number in its place.

    Raises:
        ValueError: If the text names a number that is not declared.
    """
    unknown = [key for key in numbers_in(text) if key not in numbers]
    if unknown:
        raise ValueError(f"the text names numbers that are not declared: {unknown}")
    return NUMBER.sub(lambda found: numbers[found.group(1)].shown, text)


def write_text(source_text: str, spec: TextSpec, parts: TextParts) -> str:
    """A text as its file holds it: the source text with every placeholder filled.

    Args:
        source_text: The content of `spec.source`.
        spec: Where the source text and the written file lie: the links depend on it.
        parts: What the placeholders are filled from.

    Raises:
        ValueError: If a placeholder names nothing that is declared, or a figure that this text
            does not show.
    """
    order = figures_in(source_text)
    unknown = [name for name in order if name not in parts.figures]
    if unknown:
        raise ValueError(f"the text shows figures that are not declared: {unknown}")
    not_shown = [name for name in SEE.findall(source_text) if name not in order]
    if not_shown:
        raise ValueError(f"the text names figures that it does not show: {not_shown}")
    text = moved(source_text, spec.source, spec.file)
    text = FIGURE.sub(lambda found: _figure_text(found.group(1), order, spec, parts), text)
    text = SEE.sub(lambda found: f"Figure {order.index(found.group(1)) + 1}", text)
    text = DESCRIBES.sub(lambda found: _described(_paths(found.group(1)), spec), text)
    places = places_of_numbers(source_text, parts)
    shown = [number for number in parts.numbers.values() if number.key in places]
    for name, table in (("sources", _sources_table(parts, places)),
                        ("forms", _forms_table(shown))):  # fmt: skip
        text = re.sub(rf"^\{{\{{{name}\}}\}}$", lambda _, table=table: table, text,
                      flags=re.MULTILINE)  # fmt: skip
    text = fill(text, parts.numbers)
    left = ANY_PLACEHOLDER.findall(text)
    if left:
        raise ValueError(f"placeholders that nothing fills: {left}")
    return text


def _figure_text(name: str, order: Sequence[str], spec: TextSpec, parts: TextParts) -> str:
    """One figure in a text: the picture and its caption."""
    figure = parts.figures[name]
    alt = figure.alt.replace("[", "(").replace("]", ")")  # a bracket would end it early
    picture = seen_from(f"{FIGURES_FOLDER}/{name}.png", spec.file)
    return f"![{alt}]({picture})\n\n**Figure {order.index(name) + 1}.** {figure.caption}"


def _described(paths: Sequence[str], spec: TextSpec) -> str:
    """The last lines of a section: a table with links to the files that it describes.

    It has one row, and one column for each sort of file that the section names.
    """
    of_sort: dict[str, list[str]] = {CODE: [], CONFIGS: [], LOCKS: []}
    for path in paths:
        is_lock = path.endswith(".lock.yaml") or path.startswith("configs/locks/")
        sort = LOCKS if is_lock else CONFIGS if path.startswith("configs/") else CODE
        of_sort[sort].append(f"[`{path}`]({seen_from(path, spec.file)})")
    named = {sort: ", ".join(links) for sort, links in of_sort.items() if links}
    first, *others = named
    heads = " | ".join([f"{first} that this section describes", *others])
    return "\n".join(
        [f"| {heads} |", "|---" * len(named) + "|", f"| {' | '.join(named.values())} |"]
    )


def _sources_table(parts: TextParts, places: Mapping[str, Sequence[str]]) -> str:
    """Every source file of a text, with the number of its numbers and the places that show them."""
    needed = needed_for(places, parts.specs)
    lines = ["| File | What it holds | Numbers | Shown in |", "|---|---|---|---|"]
    for source in parts.sources.values():
        resting = [number for number in parts.numbers.values()
                   if number.key in needed and source.file in number.files]  # fmt: skip
        if not resting:  # another text's source
            continue
        shown_in = {place for number in resting for place in places.get(number.key, ())}
        where = ", ".join(sorted(shown_in, key=_place_order))
        lines.append(f"| `{source.file}` | {source.holds} | {len(resting)} | {where} |")
    return "\n".join(lines)


def _forms_table(numbers: Iterable[Number]) -> str:
    """Every kind among the numbers that a text shows, with its one form and an example."""
    first_of_kind: dict[str, Number] = {}
    for number in numbers:
        first_of_kind.setdefault(number.kind, number)
    lines = ["| What is written | Its form | For example |", "|---|---|---|"]
    lines += [f"| {kind.what} | {kind.form} | {first_of_kind[name].shown} |"
              for name, kind in KINDS.items() if name in first_of_kind]  # fmt: skip
    return "\n".join(lines)


def _place_order(place: str) -> tuple[int, int, str]:
    """What stands above section 1, then the sections, then the figures, then every other place."""
    kind, _, number = place.partition(" ")
    if place == HEAD:
        return 0, 0, place
    if number.isdigit() and kind in ("section", "figure"):
        return ("section", "figure").index(kind) + 1, int(number), place
    return 3, 0, place
