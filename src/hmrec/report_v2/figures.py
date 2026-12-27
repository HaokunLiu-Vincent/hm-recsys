"""Drawing the figures of v2's texts, and writing down what they were drawn from (v2-s7-m2)."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from hmrec.report_v2 import (
    drawing,
    figure_calendar,
    figure_channels,
    figure_cost,
    figure_dcn,
    figure_dcn_built,
    figure_depth,
    figure_options,
    figure_predictions,
    figure_steps,
    figure_system,
    figure_tick,
    figure_union,
    figure_week_models,
    figure_weeks,
)
from hmrec.report_v2.drawing import Page, load_matplotlib
from hmrec.report_v2.figure_record import (
    FigureInputs,
    Material,
    code_sha256,
    file_sha256,
    png_size,
)
from hmrec.report_v2.settings import FigureSpec

DRAWINGS: Mapping[str, Callable[[FigureInputs], Page]] = {
    "system": figure_system.draw,
    "weeks": figure_calendar.draw,
    "channels_alone": figure_channels.draw,
    "union_gain": figure_union.draw,
    "depth": figure_depth.draw,
    "steps": figure_steps.draw,
    "options": figure_options.draw,
    "dcnv2": figure_dcn.draw,
    "test_weeks": figure_weeks.draw,
    "predictions": figure_predictions.draw,
    "tick": figure_tick.draw,
    "cost": figure_cost.draw,
    "dcnv2_built": figure_dcn_built.draw,
    "week_models": figure_week_models.draw,
}


def code_files(figure: str) -> tuple[Path, ...]:
    """The code that draws one figure: the shared tools and its own module."""
    own = DRAWINGS[figure].__code__.co_filename
    return Path(drawing.__file__), Path(own)


def draw_figures(
    figures: Sequence[FigureSpec], material: Material, folder: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Draw every figure.

    Args:
        figures: The figures, in the order of the report.
        material: What they are drawn from.
        folder: Where the .png files go.

    Returns:
        The rows of figures.csv (one per figure) and of figure_inputs.csv (one per input).
    """
    version = str(load_matplotlib().__version__)
    figure_rows: list[dict[str, str]] = []
    input_rows: list[dict[str, str]] = []
    for figure in figures:
        inputs = FigureInputs(figure, material)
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
