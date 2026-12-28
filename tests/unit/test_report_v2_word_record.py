"""The record of the Word version, and what is in it (hmrec.report_v2.word_record; v2-s7-m3)."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.report_v2.word import CONFIG, WordSettings, load_word_settings
from hmrec.report_v2.word_look import WORD, as_file
from hmrec.report_v2.word_record import (
    faults,
    figures_in,
    letters_in,
    made_from,
    outdated,
    record_of,
    traces_of_the_maker,
)

SETTINGS = replace(load_word_settings(Path(__file__).resolve().parents[2] / "configs"),
                   text="docs/report.md", file="docs/report.docx")  # fmt: skip
DUBLIN_CORE = "http://purl.org/dc/elements/1.1/"
CORE = '<p xmlns:dc="{}"><dc:title>A report</dc:title><dc:creator>{}</dc:creator></p>'


def word_file(
    text: str = "A report", creator: str = "", link: str = "https://example.org"
) -> bytes:
    """A small Word file: its text in two runs, one picture, one link and its properties."""
    runs = "".join(f"<w:t>{part}</w:t>" for part in (text[:3], text[3:]))
    parts = {
        "word/document.xml": f'<w:document xmlns:w="{WORD}">{runs}</w:document>',
        "word/_rels/document.xml.rels": f'<r Target="{link}"/>',
        "word/media/rId1.png": "a picture",
        "docProps/core.xml": CORE.format(DUBLIN_CORE, creator),
    }
    return as_file({name: content.encode() for name, content in parts.items()})


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repository with a report that shows two figures, its settings and its Word file."""
    for name, text in {"docs/report.md": "![One](figures/a.png)\n\n![Two](figures/b.png)\n",
                       "docs/figures/a.png": "a", "docs/figures/b.png": "b",
                       f"configs/{CONFIG}": "the settings"}.items():  # fmt: skip
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "docs/report.docx").write_bytes(word_file())
    return tmp_path


def record(root: Path, settings: WordSettings = SETTINGS) -> list[dict[str, str]]:
    made = (root / settings.file).read_bytes()
    return [dict(row) for row in record_of(made, made_from(root, settings), "3.15", settings)]


def test_the_record_names_everything_that_the_file_is_made_from(root: Path) -> None:
    rows = record(root)
    assert [(row["what"], row["name"]) for row in rows] == [
        ("word file", "docs/report.docx"),
        ("text", "docs/report.md"),
        ("figure", "docs/figures/a.png"),
        ("figure", "docs/figures/b.png"),
        ("settings", "configs/v2/final_report_word.yaml"),
        ("code", "src/hmrec/report_v2/word.py"),
        ("code", "src/hmrec/report_v2/word_look.py"),
        ("pandoc", "version"),
    ]
    values = {row["name"]: row["value"] for row in rows}
    assert values["docs/figures/a.png"] == sha256("a")
    assert values["version"] == "3.15"


@pytest.mark.parametrize(
    ("file", "text", "changed"),
    [
        ("docs/report.md", "![One](figures/a.png)\n", ["figure docs/figures/b.png",
                                                       "text docs/report.md"]),
        ("docs/figures/a.png", "another a", ["figure docs/figures/a.png"]),
        ("docs/report.docx", "saved by hand", ["word file docs/report.docx"]),
    ],
)  # fmt: skip
def test_a_word_file_that_no_longer_fits_is_found(
    root: Path, file: str, text: str, changed: list[str]
) -> None:
    rows = record(root)
    assert outdated(rows, root, SETTINGS) == []
    (root / file).write_text(text)
    assert outdated(rows, root, SETTINGS) == changed


def test_a_file_that_says_who_made_it_is_found() -> None:
    assert traces_of_the_maker(word_file()) == []
    assert traces_of_the_maker(word_file(creator="Somebody")) == [
        "docProps/core.xml: creator is 'Somebody'"
    ]
    assert traces_of_the_maker(word_file(link="file:///home/somebody/report.md")) == [
        "word/_rels/document.xml.rels: file:///home/somebody/report.md"
    ]


def test_the_file_must_hold_the_text_and_the_figures_that_went_in() -> None:
    made = word_file()
    assert (letters_in(made), figures_in(made)) == ("Areport", [sha256("a picture")])
    given = {"meta": {"title": {"t": "MetaInlines", "c": [{"t": "Str", "c": "A"}]}},
             "blocks": [{"t": "Para", "c": [{"t": "Str", "c": "report"}]}]}  # fmt: skip
    figure = {"what": "figure", "name": "a.png", "value": sha256("a picture")}
    assert faults(made, given, [figure]) == []
    # A space does not count, of whatever sort it is: a day has two at which no line ends.
    assert faults(word_file("A\u00a0report"), given, [figure]) == []
    assert faults(word_file("A repor"), given, [figure]) == [
        "the text is not the text of the report"
    ]
    assert faults(made, given, [{**figure, "value": sha256("another")}]) == [
        "the pictures are not the figures of the report"
    ]
