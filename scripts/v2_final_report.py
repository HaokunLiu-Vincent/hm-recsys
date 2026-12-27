"""CLI for the texts of v2 whose numbers have a source, on the laptop (hmrec.report_v2; v2-s7-m2).

    ... text        every text of configs/v2/final_report.yaml (the final report, the design, the
                    README), each from its source text, and their one table of numbers
    ... figures     the figures of docs/v2/figures/ and their two records (needs matplotlib)
    ... redraw      draws every figure again into a temporary folder and compares the files with
                    the committed ones (needs matplotlib); --into <folder> keeps them there
    ... word        the Word version of the final report and its record (needs pandoc);
                    --into <folder> writes the file there, and no record

`make report` runs `figures`, then `text`, and `make report-check` runs `redraw`, all in
.venv-tools; `make report-word` runs `word`. The tests compare the text, the numbers and the
records with their sources in .venv, without matplotlib and pandoc
(tests/unit/test_report_v2_files.py).
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from hmrec.logging_utils import setup_logging
from hmrec.paths import PROJECT_ROOT
from hmrec.report_v2 import word_record
from hmrec.report_v2.build import (
    ReportFiles,
    as_csv,
    load_material,
    read_table,
    write_figure_records,
    write_texts,
)
from hmrec.report_v2.figure_record import different_files
from hmrec.report_v2.figures import draw_figures
from hmrec.report_v2.word import load_word_settings, prepared
from hmrec.report_v2.word_look import reference_document, with_true_columns

logger = logging.getLogger("v2_final_report")


def main() -> int:
    """Run one command; the exit code is 1 if a redrawn figure differs from the committed one."""
    as_written = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=as_written)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("text")
    commands.add_parser("figures")
    commands.add_parser("redraw").add_argument("--into", type=Path)
    commands.add_parser("word").add_argument("--into", type=Path)
    arguments = parser.parse_args()
    setup_logging()
    files = ReportFiles(PROJECT_ROOT)
    if arguments.command == "text":
        built = write_texts(files)
        logger.info("%d numbers", len(built.material.numbers))
        for text in built.texts.values():
            lines = text.content.count("\n")
            logger.info("%s: %d of them, %d lines", text.spec.file, len(text.places), lines)
        return 0
    if arguments.command == "figures":
        settings, material = load_material(files)
        figures, inputs = draw_figures(settings.figures, material, files.figures)
        write_figure_records(files, figures, inputs)
        logger.info("%d figures from %d inputs", len(figures), len(inputs))
        return 0
    if arguments.command == "word":
        return _word(files, arguments.into)
    if arguments.into:
        return _redraw(files, arguments.into)
    with tempfile.TemporaryDirectory() as folder:
        return _redraw(files, Path(folder))


def _redraw(files: ReportFiles, folder: Path) -> int:
    """Draw every figure into a folder; 1 if a file is not the committed one, byte by byte."""
    settings, material = load_material(files)
    figures, _ = draw_figures(settings.figures, material, folder)
    different = different_files(figures, read_table(files.figure_table))
    logger.info("%d figures drawn again; not the same file: %s", len(figures), different or "none")
    return 1 if different else 0


def _word(files: ReportFiles, folder: Path | None) -> int:
    """Make the Word version of the final report; 1, and no file, if something in it is wrong."""
    settings = load_word_settings(files.configs)
    sources = word_record.made_from(files.root, settings)
    text = json.loads(_pandoc(["-f", "gfm", "-t", "json", str(files.root / settings.text)]))
    given = prepared(text, settings)
    default = _pandoc(["--print-default-data-file", "reference.docx"])
    with tempfile.TemporaryDirectory() as temporary:
        look = Path(temporary) / "reference.docx"
        look.write_bytes(reference_document(default, settings))
        written = _pandoc(
            ["-f", "json", "-t", "docx", "--fail-if-warnings", f"--reference-doc={look}",
             f"--resource-path={files.figures}", "-o", "-"],
            json.dumps(given).encode(), settings.clock)  # fmt: skip
    made = with_true_columns(written, settings)
    wrong = word_record.faults(made, given, sources)
    if wrong:
        logger.error("the Word file is not written: %s", "; ".join(wrong))
        return 1
    version = _pandoc(["--version"]).decode().split()[1]
    record = word_record.record_of(made, sources, version, settings)
    file = folder / Path(settings.file).name if folder else files.root / settings.file
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(made)
    if folder is None:
        table = as_csv(word_record.COLUMNS, record)
        (files.root / settings.record).write_text(table, encoding="utf-8")
    logger.info("%s: %d bytes, sha256 %s, by pandoc %s", file, len(made), record[0]["value"],
                version)  # fmt: skip
    return 0


def _pandoc(arguments: Sequence[str], given: bytes | None = None, clock: str = "") -> bytes:
    """What pandoc writes. `clock` is the time that it takes for now, in seconds since 1970."""
    environment = {**os.environ, "SOURCE_DATE_EPOCH": clock} if clock else None
    try:
        done = subprocess.run(["pandoc", *arguments], input=given, env=environment, check=True,
                              stdout=subprocess.PIPE)  # fmt: skip
    except FileNotFoundError:
        raise SystemExit("pandoc is not installed: brew install pandoc") from None
    return done.stdout


if __name__ == "__main__":
    sys.exit(main())
