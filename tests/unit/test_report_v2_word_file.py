"""The committed Word version of the final report fits the committed report (v2-s7-m3).

ci has no pandoc, so nothing here makes the file again. These tests compare the file with its
record, and the record with what the file was made from. If one of them fails, run
`make report-word` and commit the file together with its record.
"""

from pathlib import Path

from hmrec.report_v2.build import read_table
from hmrec.report_v2.word import load_word_settings
from hmrec.report_v2.word_record import (
    COLUMNS,
    FIGURE,
    PANDOC,
    figures_in,
    outdated,
    traces_of_the_maker,
)

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = load_word_settings(ROOT / "configs")
RECORD = read_table(ROOT / SETTINGS.record)
WORD_FILE = (ROOT / SETTINGS.file).read_bytes()


def test_nothing_changed_since_the_word_file_was_made() -> None:
    assert outdated(RECORD, ROOT, SETTINGS) == []


def test_the_record_names_the_version_of_pandoc() -> None:
    assert all(tuple(row) == COLUMNS for row in RECORD)
    assert [row["name"] for row in RECORD if row["what"] == PANDOC] == ["version"]


def test_the_word_file_holds_the_figures_of_its_record() -> None:
    figures = sorted(row["value"] for row in RECORD if row["what"] == FIGURE)
    assert figures
    assert figures_in(WORD_FILE) == figures


def test_the_word_file_does_not_say_who_made_it() -> None:
    assert traces_of_the_maker(WORD_FILE) == []
