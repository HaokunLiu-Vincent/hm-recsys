"""The report's text: its placeholders, its check for typed numbers, and its writing (v2-s7-m2).

The source text (docs/v2/final_report_v2.source.md) is markdown with these placeholders:

    {{map_blend_test}}      a number, in the form of its kind
    {{see:test_weeks}}      "Figure 9": the figure's number in the report

and, each on a line of its own:

    {{figure:test_weeks}}   the picture with its caption, or, while it is not drawn, its plan
    {{sources}}             the table of the sources: every file, and where its numbers are shown
    {{forms}}               the table of the forms: how each kind of number is written
    {{figures}}             the list of all figures

While the report is an outline, every bullet and every table that holds a number is followed by
the files the numbers come from.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from hmrec.report_v2.formats import KINDS, WORDS
from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import FigureSpec, Source

NUMBER = re.compile(r"\{\{([a-z][a-z0-9_]*)\}\}")
FIGURE = re.compile(r"^\{\{figure:([a-z0-9_]+)\}\}$", flags=re.MULTILINE)
SEE = re.compile(r"\{\{see:([a-z0-9_]+)\}\}")
ANY_PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")
HEADING = re.compile(r"^## (?:(\d+)\. )?(.+)$", flags=re.MULTILINE)
HEAD = "head"  # the lines before the first heading
FIGURES_FOLDER = "figures"
RESULTS = "results/"
# The placeholders of the generated tables. They look like numbers, so no number has these names.
TABLES = ("sources", "forms", "figures")

# What holds a digit and is no number of the report: a name, or the place of something. Each is
# taken out before the text is searched for typed numbers.
NAMES_WITH_DIGITS = (
    r"`[^`\n]+`",  # a file, a column, a setting's name
    r"\]\([^)\s]+\)",  # the target of a link
    r"<!--.*?-->",  # a note to the writer
    r"^#{1,4} \d+(?:\.\d+)*\.? ",  # the number of a heading
    r"\b[Ss]ections? \d+(?:(?:, | and | to )\d+)*",
    r"\bper hundred\b",  # the unit of a rate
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
class ReportParts:
    """What the placeholders of the source text are filled from.

    Attributes:
        numbers: Key -> number.
        figures: The figures, in the order of the report.
        sources: Short name -> source, in the order of the config.
        drawn_from: Figure -> the keys of the numbers it was drawn from.
        outline: True to name the files of every bullet's and table's numbers after it.
    """

    numbers: Mapping[str, Number]
    figures: Sequence[FigureSpec]
    sources: Mapping[str, Source]
    drawn_from: Mapping[str, Sequence[str]]
    outline: bool


def numbers_in(text: str) -> tuple[str, ...]:
    """The keys of the numbers a text shows, each once, in their order."""
    return tuple(dict.fromkeys(key for key in NUMBER.findall(text) if key not in TABLES))


def typed_numbers(source_text: str) -> list[str]:
    """Every number of the source text that is typed by hand: no placeholder and no name.

    Such a number has no source, so the report may hold none.
    """
    text = ANY_PLACEHOLDER.sub(" ", source_text)
    for name in NAMES_WITH_DIGITS:
        text = re.sub(name, " ", text, flags=re.MULTILINE | re.DOTALL)
    return TYPED.findall(text)


def sections(source_text: str) -> list[tuple[str, str]]:
    """The parts of the report: (its name, its text).

    A part is named by its heading, for example "section 7"; what stands before the first heading
    is the "head".
    """
    headings = list(HEADING.finditer(source_text))
    ends = [heading.start() for heading in headings] + [len(source_text)]
    parts = [(HEAD, source_text[: ends[0]])]
    for heading, end in zip(headings, ends[1:], strict=True):
        name = f"section {heading.group(1)}" if heading.group(1) else heading.group(2)
        parts.append((name, source_text[heading.end() : end]))
    return parts


def places_of_numbers(source_text: str, parts: ReportParts) -> dict[str, list[str]]:
    """Where each number is shown: the sections of the text, and the figures.

    A number in a figure's title or caption counts as shown by the figure.
    """
    places: dict[str, list[str]] = {}
    for heading, text in sections(source_text):
        for key in numbers_in(text):
            places.setdefault(key, []).append(heading)
    for position, figure in enumerate(parts.figures, start=1):
        in_words = numbers_in(f"{figure.title} {figure.caption} {figure.alt} {figure.chart}")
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


def write_report(source_text: str, parts: ReportParts) -> str:
    """The report: the source text with every placeholder filled.

    Raises:
        ValueError: If a placeholder names nothing that is declared.
    """
    order = [figure.name for figure in parts.figures]
    unknown = [name for pattern in (FIGURE, SEE) for name in pattern.findall(source_text)
               if name not in order]  # fmt: skip
    if unknown:
        raise ValueError(f"the text names figures that are not declared: {unknown}")
    text = _with_source_lines(source_text, parts.numbers) if parts.outline else source_text
    text = FIGURE.sub(lambda found: _figure_text(parts, order.index(found.group(1))), text)
    text = SEE.sub(lambda found: f"Figure {order.index(found.group(1)) + 1}", text)
    places = places_of_numbers(source_text, parts)
    shown = [number for number in parts.numbers.values() if number.key in places]
    for name, table in (("sources", _sources_table(parts, places)),
                        ("forms", _forms_table(shown)),
                        ("figures", _figures_table(parts))):  # fmt: skip
        text = re.sub(rf"^\{{\{{{name}\}}\}}$", lambda _, table=table: table, text,
                      flags=re.MULTILINE)  # fmt: skip
    text = fill(text, parts.numbers)
    left = ANY_PLACEHOLDER.findall(text)
    if left:
        raise ValueError(f"placeholders that nothing fills: {left}")
    return text


def _figure_text(parts: ReportParts, place: int) -> str:
    """One figure in the report: the picture and its caption, or its plan."""
    figure = parts.figures[place]
    if not figure.drawn:
        return (f"> **Figure {place + 1}, to be drawn: {figure.title}**\\\n"
                f"> {figure.chart} {figure.caption}\\\n"
                f"> <sub>{_short_files(_files_of_figure(parts, figure))}</sub>")  # fmt: skip
    alt = figure.alt.replace("[", "(").replace("]", ")")
    return (f"![{alt}]({FIGURES_FOLDER}/{figure.name}.png)\n\n"
            f"**Figure {place + 1}.** {figure.caption}")  # fmt: skip


def _files_of_figure(parts: ReportParts, figure: FigureSpec) -> list[str]:
    """The files a figure is drawn from, or, while it is planned, those it will be drawn from."""
    if not figure.drawn:
        return [parts.sources[table].file for table in figure.tables]
    keys = parts.drawn_from.get(figure.name, ())
    return [file for key in keys if key in parts.numbers for file in parts.numbers[key].files]


def _with_source_lines(source_text: str, numbers: Mapping[str, Number]) -> str:
    """The text with a line of file names after every bullet and table that holds a number."""
    written: list[str] = []
    block: list[str] = []

    def close_block() -> None:
        shown = [numbers[key] for key in numbers_in("\n".join(block)) if key in numbers]
        files = _short_files(file for number in shown for file in number.files)
        written.extend(block)
        if files and block[0].lstrip().startswith("- "):
            indent = " " * (len(block[0]) - len(block[0].lstrip()) + 2)
            written[-1] += "\\"
            written.append(f"{indent}<sub>{files}</sub>")
        elif files and block[0].startswith("|"):
            written.extend(["", f"<sub>{files}</sub>"])
        block.clear()

    for line in source_text.split("\n"):
        starts_anew = line.lstrip().startswith("- ") or not line.strip() or line.startswith("#")
        if block and starts_anew:
            close_block()
        if line.lstrip().startswith("- ") or line.startswith("|") or block:
            block.append(line)
        else:
            written.append(line)
    if block:
        close_block()
    return "\n".join(written)


def _short_files(files: Iterable[str]) -> str:
    """File names for a line below a claim, each once; the folder results/ is left out."""
    return ", ".join(f"`{file.removeprefix(RESULTS)}`" for file in dict.fromkeys(files))


def _sources_table(parts: ReportParts, places: Mapping[str, Sequence[str]]) -> str:
    """Every source file with the number of its numbers and the places that show them."""
    lines = ["| File | What it holds | Numbers | Shown in |", "|---|---|---|---|"]
    for name, source in parts.sources.items():
        resting = [number for number in parts.numbers.values() if source.file in number.files]
        shown_in = {place for number in resting for place in places.get(number.key, ())}
        shown_in |= {f"figure {position}" for position, figure in enumerate(parts.figures, start=1)
                     if name in figure.tables}  # fmt: skip
        where = ", ".join(sorted(shown_in, key=_place_order))
        lines.append(f"| `{source.file}` | {source.holds} | {len(resting)} | {where} |")
    return "\n".join(lines)


def _forms_table(numbers: Iterable[Number]) -> str:
    """Every kind among the numbers that the report shows, with its one form and an example."""
    first_of_kind: dict[str, Number] = {}
    for number in numbers:
        first_of_kind.setdefault(number.kind, number)
    lines = ["| What is written | Its form | For example |", "|---|---|---|"]
    lines += [f"| {kind.what} | {kind.form} | {first_of_kind[name].shown} |"
              for name, kind in KINDS.items() if name in first_of_kind]  # fmt: skip
    return "\n".join(lines)


def _figures_table(parts: ReportParts) -> str:
    """Every figure with its finding, its kind of chart and its tables."""
    lines = ["| Figure | Its finding | Its chart | Its tables | State |", "|---|---|---|---|---|"]
    for position, figure in enumerate(parts.figures, start=1):
        files = _short_files(_files_of_figure(parts, figure))
        state = f"drawn: `{FIGURES_FOLDER}/{figure.name}.png`" if figure.drawn else "planned"
        lines.append(f"| {position} | {figure.title} | {figure.chart} | {files} | {state} |")
    return "\n".join(lines)


def _place_order(place: str) -> tuple[int, int, str]:
    """Sections first, then figures, each by its number; then every other place."""
    kind, _, number = place.partition(" ")
    is_numbered = number.isdigit()
    return (("section", "figure").index(kind) if is_numbered and kind in ("section", "figure")
            else 2, int(number) if is_numbered else 0, place)  # fmt: skip
