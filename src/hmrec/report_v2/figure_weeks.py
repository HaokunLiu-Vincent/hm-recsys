"""The figure `test_weeks`: v2 against v1, week by week, with the scores below (v2-s7-m2).

Bars start at zero, which is v1, so their lengths are honest and a difference of a few percent is
visible. The table below gives every value the bars are drawn from.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    SYSTEM_COLOURS,
    SYSTEM_HATCHES,
    WASH,
    WIDTH,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 1.42  # the width of the row labels, left of the first column
COLUMN = (WIDTH - LABELS - MARGIN) / 7
BARS_TOP, BARS_HEIGHT = 0.5, 1.75
WEEKS_TOP = BARS_TOP + BARS_HEIGHT + 0.07
TABLE_TOP = WEEKS_TOP + 0.38
ROW = 0.185
HEIGHT = TABLE_TOP + 9 * ROW + 0.36
BAR, GAP = 0.175, 0.02
SWATCH = 0.095
NOTE_SIZE = 6.5

SYSTEMS = ("lightgbm", "dcnv2", "blend")
# The columns, by the part of a number's key that names them. DCNv2 alone was not submitted.
COLUMNS = ("val", "t1", "t2", "t3", "t4", "test", "kaggle")
WEEKS = COLUMNS[1:5]
NOT_SUBMITTED = ("dcnv2", "kaggle")
NOTHING = "\N{EN DASH}"
# The number of weeks behind a column that shows several together.
COUNTS = {"val": "rule_weeks", "test": "test_week_count"}
HIGHEST, TICKS = 0.085, (0.0, 0.02, 0.04, 0.06, 0.08)


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT)
    background = page.canvas()
    _blocks(page, background)
    _bars(page, inputs)
    _week_labels(page, inputs)
    _table(page, inputs, background)
    return page


def _column_left(column: int) -> float:
    """The left edge of a column, in inches."""
    return LABELS + column * COLUMN


def _blocks(page: Page, background: Any) -> None:
    """The three kinds of weeks: a wash behind each, and what it is above it."""
    blocks = ((0, 1, "Validation", "rankers chosen here"),
              (1, 6, "Test weeks", "opened once, after the last choice"),
              (6, 7, "Kaggle", "one week, one score each"))  # fmt: skip
    for first, end, name, note in blocks:
        left, width = _column_left(first) + 0.03, (end - first) * COLUMN - 0.06
        background.fill_between((left, left + width), 0, HEIGHT - MARGIN, color=WASH, linewidth=0,
                                zorder=0)  # fmt: skip
        middle = left + width / 2
        page.text(middle, 0.06, name, bold=True, align="center")
        lines = "\n".join(page.wrapped(note, NOTE_SIZE, width - 0.06))
        page.text(middle, 0.22, lines, size=NOTE_SIZE, colour=SECONDARY, align="center")


def _bars(page: Page, inputs: FigureInputs) -> None:
    """Three bars per column, from the zero line of v1."""
    axes = page.axes(LABELS, BARS_TOP, 7 * COLUMN, BARS_HEIGHT)
    axes.patch.set_visible(False)
    axes.set_xlim(0, 7 * COLUMN)
    axes.set_ylim(0, HIGHEST)
    axes.set_xticks([])
    axes.set_yticks(TICKS, [f"+{tick * 100:.0f}%" if tick else "v1" for tick in TICKS])
    axes.hlines(TICKS[1:], 0, 7 * COLUMN, color=GRID, linewidth=0.6, zorder=1)
    axes.axhline(0, color=BASELINE, linewidth=1.2, zorder=3)
    group = len(SYSTEMS) * BAR + (len(SYSTEMS) - 1) * GAP
    for column, name in enumerate(COLUMNS):
        left = column * COLUMN + (COLUMN - group) / 2
        for place, system in enumerate(SYSTEMS):
            if (system, name) == NOT_SUBMITTED:
                continue
            axes.bar(left + place * (BAR + GAP), inputs.value(f"gain_{system}_{name}"), width=BAR,
                     align="edge", color=SYSTEM_COLOURS[system], edgecolor=SURFACE, linewidth=0,
                     hatch=SYSTEM_HATCHES.get(system), zorder=2)  # fmt: skip


def _week_labels(page: Page, inputs: FigureInputs) -> None:
    """The name of each column, under the bars."""
    for column, name in enumerate(COLUMNS):
        is_one_week = name in (*WEEKS, "kaggle")
        # "26 Aug 2020" without its year: every week here is of one year.
        label = (
            "from\n" + inputs.shown(f"day_{name}").rsplit(" ", 1)[0]
            if is_one_week
            else f"all {inputs.shown(COUNTS[name])}"
        )
        page.text(_column_left(column) + COLUMN / 2, WEEKS_TOP, label, size=SMALL_SIZE,
                  align="center", bold=not is_one_week)  # fmt: skip


def _table(page: Page, inputs: FigureInputs, background: Any) -> None:
    """The changes and the scores behind the bars; the row labels are the legend."""
    end = _table_block(page, inputs, background, TABLE_TOP, "Change against v1", "gain", SYSTEMS)
    _table_block(page, inputs, background, end + 0.04, "MAP@12", "map", ("v1", *SYSTEMS))


def _table_block(page: Page, inputs: FigureInputs, background: Any, top: float, heading: str,
                 quantity: str, systems: tuple[str, ...]) -> float:  # fmt: skip
    """One block of rows; returns where it ends."""
    background.hlines(top, MARGIN, WIDTH - MARGIN, color=BASELINE, linewidth=0.6)
    first = top + 0.06
    page.text(MARGIN, first, heading, size=SMALL_SIZE, bold=True)
    for row, system in enumerate(systems, start=1):
        line = first + row * ROW
        background.bar(MARGIN, SWATCH, width=SWATCH, bottom=line - 0.005, align="edge",
                       color=SYSTEM_COLOURS[system], edgecolor=SURFACE, linewidth=0,
                       hatch=SYSTEM_HATCHES.get(system))  # fmt: skip
        page.text(MARGIN + 0.15, line, inputs.word("system_words", system, "words"),
                  size=SMALL_SIZE)  # fmt: skip
        for column, name in enumerate(COLUMNS):
            if (system, name) == NOT_SUBMITTED:
                shown = NOTHING
            elif quantity == "map" and name == "kaggle":
                shown = inputs.shown(f"kaggle_{system}")
            else:
                shown = inputs.shown(f"{quantity}_{system}_{name}")
            page.text(_column_left(column) + COLUMN / 2, line, shown, size=SMALL_SIZE,
                      align="center")  # fmt: skip
    return first + (len(systems) + 1) * ROW
