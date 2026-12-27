"""CLI for the texts of v2 whose numbers have a source, on the laptop (hmrec.report_v2; v2-s7-m2).

    ... text        every text of configs/v2/final_report.yaml (the final report, the design, the
                    README), each from its source text, and their one table of numbers
    ... figures     the figures of docs/v2/figures/ and their two records (needs matplotlib)
    ... redraw      draws every figure again into a temporary folder and compares the files with
                    the committed ones (needs matplotlib); --into <folder> keeps them there

`make report` runs `figures`, then `text`, and `make report-check` runs `redraw`, all in
.venv-tools. The tests compare the text, the numbers and the figures' records with their sources
in .venv, without matplotlib (tests/unit/test_report_v2_files.py).
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from hmrec.logging_utils import setup_logging
from hmrec.paths import PROJECT_ROOT
from hmrec.report_v2.build import (
    ReportFiles,
    load_material,
    read_table,
    write_figure_records,
    write_texts,
)
from hmrec.report_v2.figure_record import different_files
from hmrec.report_v2.figures import draw_figures

logger = logging.getLogger("v2_final_report")


def main() -> int:
    """Run one command; the exit code is 1 if a redrawn figure differs from the committed one."""
    as_written = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=as_written)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("text")
    commands.add_parser("figures")
    redraw = commands.add_parser("redraw")
    redraw.add_argument("--into", type=Path)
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


if __name__ == "__main__":
    sys.exit(main())
