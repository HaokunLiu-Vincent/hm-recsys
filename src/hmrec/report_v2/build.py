"""The files of the report: where they lie, and writing them (v2-s7-m2).

Everything here is a view of committed records, written whole each time. The records themselves,
below results/ and configs/, are only read.
"""

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.report_v2.figure_record import (
    FIGURE_COLUMNS,
    INPUT_COLUMNS,
    Material,
    numbers_drawn,
)
from hmrec.report_v2.numbers import COLUMNS, compute_numbers, table_rows
from hmrec.report_v2.series import read_series
from hmrec.report_v2.settings import ReportSettings, load_report_settings
from hmrec.report_v2.tables import SourceFiles
from hmrec.report_v2.text import ReportParts, places_of_numbers, write_report

NOTE = """<!-- Written by scripts/v2_final_report.py from docs/v2/final_report_v2.source.md and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->
"""


@dataclass(frozen=True)
class ReportFiles:
    """The files of the report below the root of the repository."""

    root: Path

    @property
    def configs(self) -> Path:
        """The folder of the configs."""
        return self.root / "configs"

    @property
    def source_text(self) -> Path:
        """The text, with a placeholder for every number."""
        return self.root / "docs" / "v2" / "final_report_v2.source.md"

    @property
    def report(self) -> Path:
        """The report."""
        return self.root / "docs" / "v2" / "final_report_v2.md"

    @property
    def numbers(self) -> Path:
        """The table of every number with its source."""
        return self.root / "docs" / "v2" / "final_report_v2.numbers.csv"

    @property
    def figures(self) -> Path:
        """The folder of the figures."""
        return self.root / "docs" / "v2" / "figures"

    @property
    def figure_table(self) -> Path:
        """One row per figure: its file and the code that drew it."""
        return self.figures / "figures.csv"

    @property
    def figure_inputs(self) -> Path:
        """One row per number and word that a figure was drawn from."""
        return self.figures / "figure_inputs.csv"


@dataclass(frozen=True)
class BuiltTexts:
    """The report and its table of numbers as they must be now.

    Attributes:
        settings: The config they were built from.
        material: The numbers, lists and series.
        places: Key -> where the number is shown.
        numbers_table: The content of final_report_v2.numbers.csv.
        report: The content of final_report_v2.md.
    """

    settings: ReportSettings
    material: Material
    places: Mapping[str, Sequence[str]]
    numbers_table: str
    report: str


def load_material(files: ReportFiles) -> tuple[ReportSettings, Material]:
    """Read the config, and compute every number and series from the committed files."""
    settings = load_report_settings(files.configs)
    committed = SourceFiles(files.root)
    numbers = compute_numbers(settings.numbers, settings.sources, committed)
    series = read_series(settings.series, settings.sources, committed)
    return settings, Material(numbers, settings.names, series)


def build_texts(files: ReportFiles) -> BuiltTexts:
    """Compute the report and its table of numbers, and write nothing."""
    settings, material = load_material(files)
    source_text = files.source_text.read_text(encoding="utf-8")
    drawn_from = numbers_drawn(read_table(files.figure_inputs))
    parts = ReportParts(material.numbers, settings.figures, settings.sources, drawn_from)
    places = places_of_numbers(source_text, parts)
    numbers_table = as_csv(COLUMNS, table_rows(material.numbers, places))
    report = NOTE + "\n" + write_report(source_text, parts)
    return BuiltTexts(settings, material, places, numbers_table, report)


def write_texts(files: ReportFiles) -> BuiltTexts:
    """Write the report and its table of numbers."""
    built = build_texts(files)
    files.numbers.write_text(built.numbers_table, encoding="utf-8")
    files.report.write_text(built.report, encoding="utf-8")
    return built


def write_figure_records(
    files: ReportFiles, figures: Sequence[Mapping[str, str]], inputs: Sequence[Mapping[str, str]]
) -> None:
    """Write the two tables of the figures, after all of them were drawn."""
    files.figure_table.write_text(as_csv(FIGURE_COLUMNS, figures), encoding="utf-8")
    files.figure_inputs.write_text(as_csv(INPUT_COLUMNS, inputs), encoding="utf-8")


def as_csv(columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    """The text of a .csv file with these columns."""
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def read_table(path: Path) -> list[dict[str, str]]:
    """The rows of a .csv file; none if it is not there yet."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
