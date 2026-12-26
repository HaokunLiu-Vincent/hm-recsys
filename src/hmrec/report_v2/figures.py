"""Drawing the figures of the report, and writing down what they were drawn from (v2-s7-m2)."""

from collections.abc import Callable, Mapping
from pathlib import Path

from hmrec.report_v2 import drawing, figure_channels, figure_system, figure_weeks
from hmrec.report_v2.drawing import Page, load_matplotlib
from hmrec.report_v2.figure_record import FigureInputs, code_sha256, file_sha256, png_size
from hmrec.report_v2.numbers import Number
from hmrec.report_v2.settings import ReportSettings

DRAWINGS: Mapping[str, Callable[[FigureInputs], Page]] = {
    "system": figure_system.draw,
    "channels_alone": figure_channels.draw,
    "test_weeks": figure_weeks.draw,
}


def code_files(figure: str) -> tuple[Path, ...]:
    """The code that draws one figure: the shared tools and its own module."""
    own = DRAWINGS[figure].__code__.co_filename
    return Path(drawing.__file__), Path(own)


def draw_figures(
    settings: ReportSettings, numbers: Mapping[str, Number], folder: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Draw every figure that is not only planned.

    Args:
        settings: The config of the report.
        numbers: Key -> number.
        folder: Where the .png files go.

    Returns:
        The rows of figures.csv (one per figure) and of figure_inputs.csv (one per input).
    """
    version = str(load_matplotlib().__version__)
    figure_rows: list[dict[str, str]] = []
    input_rows: list[dict[str, str]] = []
    for figure in settings.figures:
        if not figure.drawn:
            continue
        inputs = FigureInputs(figure, numbers, settings.names)
        file = folder / f"{figure.name}.png"
        DRAWINGS[figure.name](inputs).save(file)
        rows = inputs.rows()
        width, height = png_size(file)
        input_rows += rows
        figure_rows.append(
            {"figure": figure.name, "file": file.name, "width_px": str(width),
             "height_px": str(height), "inputs": str(len(rows)), "sha256": file_sha256(file),
             "code_sha256": code_sha256(code_files(figure.name)), "matplotlib": version}
        )  # fmt: skip
    return figure_rows, input_rows
