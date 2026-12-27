"""The files of the texts: where they lie, and writing them (v2-s7-m2, m3).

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
from hmrec.report_v2.settings import ReportSettings, TextSpec, load_report_settings
from hmrec.report_v2.tables import SourceFiles
from hmrec.report_v2.text import TextParts, places_of_numbers, write_text

NOTE = """<!-- Written by scripts/v2_final_report.py from {source} and
configs/v2/final_report.yaml. Do not edit it here: change the source text, then `make report`. -->
"""


@dataclass(frozen=True)
class ReportFiles:
    """The files that all texts share, below the root of the repository.

    Where the texts themselves lie is in the config (hmrec.report_v2.settings.TextSpec).
    """

    root: Path

    @property
    def configs(self) -> Path:
        """The folder of the configs."""
        return self.root / "configs"

    @property
    def numbers(self) -> Path:
        """The table of every number of every text with its source."""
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
class BuiltText:
    """One text as it must be now.

    Attributes:
        spec: Where its source text and its file lie.
        source_text: The content of its source text.
        content: The content of its file.
        places: Key -> where the text shows the number.
    """

    spec: TextSpec
    source_text: str
    content: str
    places: Mapping[str, Sequence[str]]


@dataclass(frozen=True)
class BuiltTexts:
    """Every text and the table of the numbers as they must be now.

    Attributes:
        settings: The config they were built from.
        material: The numbers, lists and series.
        texts: Short name -> text.
        numbers_table: The content of final_report_v2.numbers.csv.
    """

    settings: ReportSettings
    material: Material
    texts: Mapping[str, BuiltText]
    numbers_table: str


def load_material(files: ReportFiles) -> tuple[ReportSettings, Material]:
    """Read the config, and compute every number and series from the committed files."""
    settings = load_report_settings(files.configs)
    committed = SourceFiles(files.root)
    numbers = compute_numbers(settings.numbers, settings.sources, committed)
    series = read_series(settings.series, settings.sources, committed)
    return settings, Material(numbers, settings.names, series)


def build_texts(files: ReportFiles) -> BuiltTexts:
    """Compute every text and the table of the numbers, and write nothing."""
    settings, material = load_material(files)
    drawn_from = numbers_drawn(read_table(files.figure_inputs))
    figures = {figure.name: figure for figure in settings.figures}
    parts = TextParts(material.numbers, settings.numbers, figures, settings.sources, drawn_from)
    texts = {name: _build_text(files, spec, parts) for name, spec in settings.texts.items()}
    numbers_table = as_csv(COLUMNS, table_rows(material.numbers, places_in_all(texts)))
    return BuiltTexts(settings, material, texts, numbers_table)


def _build_text(files: ReportFiles, spec: TextSpec, parts: TextParts) -> BuiltText:
    """Compute one text."""
    source_text = (files.root / spec.source).read_text(encoding="utf-8")
    content = NOTE.format(source=spec.source) + "\n" + write_text(source_text, spec, parts)
    return BuiltText(spec, source_text, content, places_of_numbers(source_text, parts))


def places_in_all(texts: Mapping[str, BuiltText]) -> dict[str, list[str]]:
    """Key -> one entry for each text that shows the number: "report: section 1, figure 2"."""
    places: dict[str, list[str]] = {}
    for name, text in texts.items():
        for key, shown_in in text.places.items():
            places.setdefault(key, []).append(f"{name}: {', '.join(shown_in)}")
    return places


def write_texts(files: ReportFiles) -> BuiltTexts:
    """Write every text and the table of the numbers."""
    built = build_texts(files)
    files.numbers.write_text(built.numbers_table, encoding="utf-8")
    for text in built.texts.values():
        (files.root / text.spec.file).write_text(text.content, encoding="utf-8")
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
