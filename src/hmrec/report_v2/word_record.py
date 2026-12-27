"""What the Word version of the final report was made from, and what is in it (v2-s7-m3).

ci has no pandoc, so no test can make the file again. As for the figures, a record holds what the
file was made from, one row each:

    word file   the file itself, by its path from the root, and its sha256
    text        the report, and its sha256
    figure      each figure that the report shows, and its sha256
    settings    configs/v2/final_report_word.yaml, and its sha256
    code        each module that changes the text or the look, and its sha256
    pandoc      the version that wrote the file

A test then finds a Word file that no longer fits: the report changed, or a figure, the settings,
the code, or the file itself. And before a file is written, faults() reads what is in it.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from xml.etree import ElementTree

from hmrec.report_v2.figure_record import file_sha256
from hmrec.report_v2.links import path_from_root, pictures
from hmrec.report_v2.tables import Row
from hmrec.report_v2.word import CONFIG, Tree, WordSettings, printed_text
from hmrec.report_v2.word_look import DOCUMENT, WORD, parts_of

COLUMNS = ("what", "name", "value")
WORD_FILE, TEXT, FIGURE, SETTINGS, CODE, PANDOC = (
    "word file", "text", "figure", "settings", "code", "pandoc")  # fmt: skip
CODE_FILES = ("word.py", "word_look.py")

# What the properties of the file may say: its title, its language, its day, and what pandoc writes
# into every file (the counts among it are not those of this file; Word corrects them on saving).
PROPERTIES = frozenset({
    "title", "language", "created", "modified", "Application", "AppVersion", "Template",
    "TotalTime", "Pages", "Words", "Characters", "CharactersWithSpaces", "Lines", "Paragraphs",
    "DocSecurity", "ScaleCrop", "LinksUpToDate", "SharedDoc", "HyperlinksChanged"})  # fmt: skip
COMPUTER_PATH = re.compile(r"(?:/Users/|/home/|/private/|/tmp/|file:/|\b[A-Z]:\\)[^\s<\"]*")


def made_from(root: Path, settings: WordSettings) -> list[Row]:
    """The rows of everything that the Word file is made from, as the files are now."""
    text = (root / settings.text).read_text(encoding="utf-8")
    figures = [path_from_root(target, settings.text) for target in pictures(text)]
    files = [(TEXT, settings.text), *((FIGURE, figure) for figure in figures),
             (SETTINGS, f"configs/{CONFIG}")]  # fmt: skip
    rows = [_row(what, name, file_sha256(root / name)) for what, name in files]
    here = Path(__file__)
    return rows + [_row(CODE, f"src/hmrec/report_v2/{name}", file_sha256(here.with_name(name)))
                   for name in CODE_FILES]  # fmt: skip


def record_of(
    made: bytes, sources: Iterable[Row], pandoc: str, settings: WordSettings
) -> list[Row]:
    """The whole record of a Word file: the file, what it was made from, and pandoc's version."""
    return [_row(WORD_FILE, settings.file, hashlib.sha256(made).hexdigest()), *sources,
            _row(PANDOC, "version", pandoc)]  # fmt: skip


def _row(what: str, name: str, value: str) -> Row:
    """One row of the record."""
    return dict(zip(COLUMNS, (what, name, value), strict=True))


def outdated(record: Iterable[Row], root: Path, settings: WordSettings) -> list[str]:
    """What changed since the Word file was made, in words; empty if the file still fits.

    Args:
        record: The rows of the record.
        root: The root of the repository.
        settings: Which text is the original, and where the Word file lies.
    """
    file = _row(WORD_FILE, settings.file, file_sha256(root / settings.file))
    now = _by_name([file, *made_from(root, settings)])
    then = _by_name(row for row in record if row["what"] != PANDOC)
    return [f"{what} {name}" for what, name in sorted(then.keys() | now.keys())
            if then.get((what, name)) != now.get((what, name))]  # fmt: skip


def _by_name(rows: Iterable[Row]) -> dict[tuple[str, str], str]:
    """(What a file is for the Word file, its name) -> its sha256."""
    return {(row["what"], row["name"]): row["value"] for row in rows}


# ---------------------------------------------------------------- what is in the file


def faults(made: bytes, given: Tree, sources: Iterable[Row]) -> list[str]:
    """What is wrong with a Word file that pandoc has written, in words; empty if nothing is.

    Args:
        made: The Word file.
        given: The text that pandoc was given (hmrec.report_v2.word.prepared).
        sources: What the file was made from (made_from), its figures among it.
    """
    found = traces_of_the_maker(made)
    if letters_in(made) != "".join(printed_text(given).split()):
        found.append("the text is not the text of the report")
    if figures_in(made) != sorted(row["value"] for row in sources if row["what"] == FIGURE):
        found.append("the pictures are not the figures of the report")
    return found


def traces_of_the_maker(made: bytes) -> list[str]:
    """What in a Word file says who made it, or on which computer; empty as it has to be."""
    found: list[str] = []
    for name, content in _xml_parts(made).items():
        found += [f"{name}: {path}" for path in COMPUTER_PATH.findall(content.decode("utf-8"))]
        if name.startswith("docProps/"):
            held = {node.tag.rpartition("}")[2]: node.text or ""
                    for node in ElementTree.fromstring(content).iter()}  # fmt: skip
            found += [f"{name}: {tag} is {text!r}" for tag, text in held.items()
                      if text.strip() and tag not in PROPERTIES]  # fmt: skip
    return found


def figures_in(made: bytes) -> list[str]:
    """The sha256 of each picture in a Word file, sorted."""
    return sorted(hashlib.sha256(content).hexdigest() for name, content in parts_of(made).items()
                  if name.startswith("word/media/"))  # fmt: skip


def letters_in(made: bytes) -> str:
    """The text of a Word file, without its spaces."""
    document = ElementTree.fromstring(parts_of(made)[DOCUMENT])
    return "".join("".join(node.text or "" for node in document.iter(f"{{{WORD}}}t")).split())


def _xml_parts(made: bytes) -> Mapping[str, bytes]:
    """The parts of a Word file that hold text, by name."""
    return {name: content for name, content in parts_of(made).items()
            if name.endswith((".xml", ".rels"))}  # fmt: skip
