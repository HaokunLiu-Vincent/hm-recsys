"""The page of the map, written from the config and from the files themselves (v2-s7-m3).

The page holds, in this order: what it is for, the short names that the lines use, its parts with
their numbers of files, where to begin reading, the layers, every part with its groups of files and
its configs, what builds and checks the code, and the tests. Every number in it is counted here.
"""

import re
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from posixpath import dirname, relpath

from hmrec.code_map.files import (
    CODE_ENDINGS,
    CONFIG_ENDINGS,
    CONFIG_FOLDER,
    files_below,
    imported_files,
    own_line,
)
from hmrec.code_map.places import place_files
from hmrec.code_map.settings import CONFIG, MapSettings, Part

PACKAGE_FOLDER = "src/hmrec/"  # the map shows a file of the package by its path below this folder
MARK = "●"
CODE_SPAN = re.compile(r"(`[^`]*`)")
PUNCTUATION = re.compile(r"[^\w\- ]")
WIDTH = 100  # characters in a line of a paragraph, as in the documents written by hand


@dataclass(frozen=True)
class MapFiles:
    """The files of the map, each with its place and its line.

    Attributes:
        code: Every code file of the folders of the map, by its path from the root.
        configs: Every config.
        places: Name of the config -> the files that stand there (hmrec.code_map.places).
        lines: File -> its line as the map shows it, in markdown. A line of the config in place of
            the file's own is in italics.
        marked: The files that the weekly run or its service imports.
    """

    code: tuple[str, ...]
    configs: tuple[str, ...]
    places: dict[str, tuple[str, ...]]
    lines: dict[str, str]
    marked: frozenset[str]


def find_files(root: Path, settings: MapSettings) -> MapFiles:
    """Find every file, its place and its line.

    Args:
        root: The root of the repository.
        settings: The config of the map.

    Returns:
        The files of the map.

    Raises:
        ValueError: If a file has no place or no line, or if the config names a file that is not
            there.
    """
    code = [file for folder in settings.folders for file in files_below(root, folder, CODE_ENDINGS)]
    configs = files_below(root, CONFIG_FOLDER, CONFIG_ENDINGS)
    code_names = [name for part in settings.parts for group in part.groups for name in group.files]
    config_names = [name for part in settings.parts for name in part.configs]
    places = {**place_files(code_names, code), **place_files(config_names, configs)}
    own = {file: own_line(root, file) for file in (*code, *configs)}
    unknown = sorted(set(settings.lines) - set(own))
    if unknown:
        raise ValueError(f"{CONFIG}: `lines` names files that are not in the map: {unknown}")
    silent = sorted(file for file, line in own.items() if not line and file not in settings.lines)
    if silent:
        raise ValueError(f"these files say nothing of themselves, and {CONFIG} neither: {silent}")
    lines = {file: shown_line(line) for file, line in own.items()}
    lines |= {file: italic(shown_line(other.line)) for file, other in settings.lines.items()}
    marked = imported_files(root, settings.weekly_run)
    return MapFiles(tuple(code), tuple(configs), places, lines, marked)


def shown_line(line: str) -> str:
    """A file's line as markdown shows it unchanged: a sign that markdown reads is escaped.

    A text between backticks stays code. A | ends a table's cell even there, so it is escaped
    everywhere.
    """
    pieces = CODE_SPAN.split(line.replace("|", "\\|"))
    plain = [piece if piece.startswith("`") else piece.replace("*", "\\*").replace("<", "&lt;")
             for piece in pieces]  # fmt: skip
    return "".join(plain)


def italic(text: str) -> str:
    """A line in italics."""
    return f"*{text}*"


def paragraph(text: str) -> str:
    """A paragraph broken into lines at its spaces, never inside a word or a path."""
    return textwrap.fill(text, WIDTH, break_long_words=False, break_on_hyphens=False)


def link(settings: MapSettings, file: str) -> str:
    """A link from the map to a file, with the path that the map shows for it."""
    name = file.removeprefix(PACKAGE_FOLDER)
    return f"[`{name}`]({relpath(file, dirname(settings.file))})"


def anchor(title: str) -> str:
    """The anchor that GitHub gives a heading: lower case, no punctuation, hyphens for spaces."""
    return PUNCTUATION.sub("", title.lower()).replace(" ", "-")


def file_row(settings: MapSettings, files: MapFiles, file: str) -> str:
    """The one row of a code file or of a config."""
    mark = MARK if file in files.marked else ""
    return f"| {mark} | {link(settings, file)} | {files.lines[file]} |"


def _table(settings: MapSettings, files: MapFiles, names: Iterable[str]) -> list[str]:
    """The rows of the files that these names of the config take, with the table's head."""
    rows = [file_row(settings, files, file) for name in names for file in files.places[name]]
    return ["| | File | What it says of itself |", "|---|---|---|", *rows]


def _part_section(settings: MapSettings, files: MapFiles, part: Part) -> str:
    """One part: its paragraph, a table for each group, and its configs."""
    blocks = [f"## {part.title}", paragraph(part.text)]
    for group in part.groups:
        blocks += [f"### {group.title}", "\n".join(_table(settings, files, group.files))]
    if part.configs:
        blocks += ["**Configs**", "\n".join(_table(settings, files, part.configs))]
    return "\n\n".join(blocks)


def _part_files(files: MapFiles, part: Part) -> list[str]:
    """The code files of a part."""
    return [file for group in part.groups for name in group.files for file in files.places[name]]


def _contents(settings: MapSettings, files: MapFiles) -> str:
    """The table of the parts: how many files each has, and how many the weekly run imports."""
    rows = ["| Part | Code files | Of them marked | Configs |", "|---|---|---|---|"]
    for part in settings.parts:
        own = _part_files(files, part)
        marked = sum(file in files.marked for file in own)
        configs = sum(len(files.places[name]) for name in part.configs)
        cells = [f"[{part.title}](#{anchor(part.title)})", len(own), marked or "", configs or ""]
        rows.append(f"| {' | '.join(str(cell) for cell in cells)} |")
    total = [len(files.code), sum(file in files.marked for file in files.code), len(files.configs)]
    rows.append(f"| **Together** | {' | '.join(f'**{number}**' for number in total)} |")
    return "\n".join(rows)


def _opening(settings: MapSettings, files: MapFiles) -> list[str]:
    """What the page is, how to read a row, and the names that the rows use."""
    how = (
        "**How to read a row.** The text of a row is the first line of the file itself, as it "
        "stands there. A line in italics is not the file's own: "
        f"{link(settings, CONFIG)} gives it, with the reason. "
        "A path below `src/hmrec/` is shown without that beginning. "
        f"The sign {MARK} marks a file that the weekly run or its service imports, directly or "
        "through other files. So the file can be loaded there, and it need not run every week."
    )
    written = (
        "This page is written by `make code-map` and never edited by hand. A test fails when a "
        "file is missing here, or when its first line has changed."
    )
    names = ["| In the rows | What it means |", "|---|---|"]
    names += [f"| {name} | {meaning} |" for name, meaning in settings.names.items()]
    return [settings.opening, paragraph(how), paragraph(written),
            "**The short names in the rows**", "\n".join(names),
            "**The parts**", _contents(settings, files)]  # fmt: skip


def _reading(settings: MapSettings, files: MapFiles) -> list[str]:
    """Where to begin reading, as a numbered list."""
    missing = [step.file for step in settings.reading if step.file not in files.lines]
    if missing:
        raise ValueError(f"{CONFIG}: `reading` names files that are not in the map: {missing}")
    steps = [f"{number}. {link(settings, step.file)}: {step.why}"
             for number, step in enumerate(settings.reading, start=1)]  # fmt: skip
    intro = (
        "These files hold the heart of the system that is served. The rule on dates and the "
        "measure come first, then the stages in the order in which the data pass through them, "
        "then the weekly run and the service. Each file says at its top what it does and why."
    )
    return ["## Where to begin reading", paragraph(intro), "\n".join(steps)]


def _around(settings: MapSettings, root: Path) -> list[str]:
    """What builds and checks the code, and the tests with a rule for the whole repository."""
    missing = [file for file in (*settings.around, *settings.guards) if not (root / file).is_file()]
    if missing:
        raise ValueError(
            f"{CONFIG}: `around` or `guards` names files that are not there: {missing}"
        )
    build = ["| File | What it does |", "|---|---|"]
    build += [f"| {link(settings, file)} | {line} |" for file, line in settings.around.items()]
    guards = ["| Test | The rule it holds |", "|---|---|"]
    guards += [f"| {link(settings, file)} | {rule} |" for file, rule in settings.guards.items()]
    return ["## What builds and checks the code", "\n".join(build),
            "## The tests", settings.tests, "\n".join(guards)]  # fmt: skip


def page_blocks(root: Path, settings: MapSettings, files: MapFiles) -> Sequence[str]:
    """The blocks of the page, in their order. Between two of them stands an empty line."""
    parts = [_part_section(settings, files, part) for part in settings.parts]
    return ["# The code, file by file", *_opening(settings, files), *_reading(settings, files),
            "## The layers", settings.layers, *parts, *_around(settings, root)]  # fmt: skip


def map_text(root: Path, settings: MapSettings) -> str:
    """The whole map, as the file holds it.

    Args:
        root: The root of the repository.
        settings: The config of the map.

    Returns:
        The markdown of the page, with a line break at its end.

    Raises:
        ValueError: If a file has no place or no line, or if the config names one that is not
            there.
    """
    files = find_files(root, settings)
    return "\n\n".join(page_blocks(root, settings, files)) + "\n"
