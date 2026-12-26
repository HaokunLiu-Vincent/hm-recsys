"""The figure `union_gain`: what each channel is worth to the union (v2-s7-m2).

Two bars per channel, for the list that is served and for the longest one, from a zero line that
means "the same without it". Purchases of new articles have a panel of their own, because its
changes are many times larger.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    RECALL_RAMP,
    SECONDARY,
    SMALL_SIZE,
    Page,
    percents,
    square,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 1.72
PLOT = 3.72
VALUES = (LABELS + PLOT + 0.72, LABELS + PLOT + 1.5)  # where the two columns of values end
HEAD = 0.36
ROW = 0.27
BAR, BETWEEN = 0.092, 0.018
AXIS = 0.24  # the ticks below a panel
SECOND_HEAD = 0.24

DEPTHS = ("d800", "d1500")
LENGTHS = ("depth_served", "depth_deep")
COLOURS = (RECALL_RAMP[1], RECALL_RAMP[2])
ALL, ALL_TICKS = (-0.02, 0.045), (-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04)
NEW, NEW_TICKS = (0.0, 0.26), (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    channels = inputs.items("union_channels")
    first_height = len(channels) * ROW
    second = HEAD + first_height + AXIS + SECOND_HEAD
    page = Page(inputs.title, second + ROW + AXIS, inputs.note)
    _head(page, inputs)
    axes = _panel(page, HEAD, len(channels), ALL, ALL_TICKS)
    rule = inputs.value("min_improvement")
    axes.vlines(rule, 0, len(channels), color=SECONDARY, linewidth=0.8, linestyles=(0, (4, 3)))
    page.text(LABELS + (rule - ALL[0]) / (ALL[1] - ALL[0]) * PLOT + 0.05, HEAD + first_height
              - 0.14, f"the {inputs.shown('min_improvement')} of the rule", size=SMALL_SIZE - 0.5,
              colour=SECONDARY)  # fmt: skip
    for row, channel in enumerate(channels):
        words = inputs.word("channels", channel, "words")
        _row(page, axes, inputs, (HEAD, row), words, f"worth_{channel}")
    heading = "Purchases of new articles only"
    page.text(MARGIN, second - 0.17, heading, size=SMALL_SIZE, bold=True)
    page.text(MARGIN + page.width_of(heading, SMALL_SIZE, bold=True) + 0.08, second - 0.17,
              "(on another scale)", size=SMALL_SIZE, colour=SECONDARY)  # fmt: skip
    axes = _panel(page, second, 1, NEW, NEW_TICKS)
    _row(page, axes, inputs, (second, 0), inputs.word("channels", "r7", "words"), "worth_new")
    return page


def _head(page: Page, inputs: FigureInputs) -> None:
    """The names of the columns; the two lengths of the list carry the colours of their bars."""
    canvas = page.canvas()
    page.text(MARGIN, 0.13, "All purchases", size=SMALL_SIZE, bold=True)
    page.text(LABELS, 0.13, "How much more the union finds with the channel", size=SMALL_SIZE,
              bold=True)  # fmt: skip
    for end, length, name, colour in zip(VALUES, LENGTHS, ("served", "longest"), COLOURS,
                                         strict=True):  # fmt: skip
        square(canvas, end - page.width_of(name, SMALL_SIZE, bold=True) - 0.14, 0.025, colour)
        page.text(end, 0.02, name, size=SMALL_SIZE, bold=True, align="right")
        page.text(end, 0.14, inputs.shown(length), size=SMALL_SIZE, align="right")


def _panel(page: Page, top: float, rows: int, reach: tuple[float, float],
           ticks: tuple[float, ...]) -> Any:  # fmt: skip
    """Axes for some rows of bars, with a grid and the zero line."""
    axes = page.axes(LABELS, top, PLOT, rows * ROW)
    axes.set_xlim(*reach)
    axes.set_ylim(rows, 0)
    axes.set_yticks([])
    axes.set_xticks(ticks, percents(ticks, signed=True))
    axes.vlines(ticks, 0, rows, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, rows, color=BASELINE, linewidth=1.2, zorder=3)
    return axes


def _row(page: Page, axes: Any, inputs: FigureInputs, place: tuple[float, int], words: str,
         key: str) -> None:  # fmt: skip
    """One channel: its name, a bar per length of the list, and both values.

    Args:
        page: The page.
        axes: The panel.
        inputs: The figure's numbers.
        place: The top of the panel in inches, and the row in it.
        words: The channel's name.
        key: The key of its two numbers without the length of the list.
    """
    panel_top, row = place
    text_top = panel_top + row * ROW + 0.075
    page.text(MARGIN, text_top, words, size=SMALL_SIZE)
    first = row + (ROW - 2 * BAR - BETWEEN) / 2 / ROW
    for position, (depth, colour, end) in enumerate(zip(DEPTHS, COLOURS, VALUES, strict=True)):
        axes.barh(first + position * (BAR + BETWEEN) / ROW, inputs.value(f"{key}_{depth}"),
                  height=BAR / ROW, align="edge", color=colour, linewidth=0, zorder=2)  # fmt: skip
        page.text(end, text_top, inputs.shown(f"{key}_{depth}"), size=SMALL_SIZE, align="right")
