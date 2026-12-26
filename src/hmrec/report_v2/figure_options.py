"""The figure `options`: every option of the LightGBM ranker that was tried (v2-s7-m2).

One dot per option at its change of MAP@12 against the choice before it. An option passes only if
it is better by enough and in enough weeks, so the weeks stand beside the change.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    SWATCH,
    SYSTEM_COLOURS,
    Page,
    percents,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 2.3
PLOT = 3.06
VALUES = LABELS + PLOT + 0.66  # where the column of changes ends
WEEKS = VALUES + 0.26
HEAD = 0.26
ROW = 0.185
HEADING = 0.26  # the line that names what a block of options is compared with
FOOT = 0.22

# A column: its left or right edge, its name, and how it is aligned.
COLUMNS = ((MARGIN, "Option", "left"), (LABELS, "Change of MAP@12", "left"),
           (VALUES, "Change", "right"), (WEEKS, "Weeks better", "left"))  # fmt: skip

REACH = (-0.016, 0.03)
TICKS = (-0.01, 0.0, 0.01, 0.02, 0.03)
BLOCKS = (("first", "Against v2's candidates, the rest like v1"),
          ("passed", "Against the choice after that, with those features"))  # fmt: skip
DOT = 34  # points squared


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    options = inputs.items("ranker_options")
    blocks = [(heading, [option for option in options
                         if inputs.word("ranker_options", option, "against") == against])
              for against, heading in BLOCKS]  # fmt: skip
    height = HEAD + len(options) * ROW + len(blocks) * HEADING
    page = Page(inputs.title, height + FOOT, inputs.note)
    canvas = page.canvas()
    axes = _frame(page, HEAD, height - HEAD, inputs.value("min_improvement"))
    for edge, words, align in COLUMNS:
        page.text(edge, 0.02, words, size=SMALL_SIZE, bold=True, align=align)
    top = HEAD
    for heading, members in blocks:
        page.text(MARGIN, top + 0.09, heading, size=SMALL_SIZE - 0.5, colour=SECONDARY)
        top += HEADING
        for option in members:
            _option(page, canvas, axes, inputs, top, option)
            top += ROW
    return page


def _frame(page: Page, top: float, height: float, rule: float) -> Any:
    """The axis of changes over all rows, in inches downwards, with the rule's line."""
    axes = page.axes(LABELS, top, PLOT, height)
    axes.set_xlim(*REACH)
    axes.set_ylim(height, 0)
    axes.set_yticks([])
    axes.set_xticks(TICKS, percents(TICKS, signed=True))
    axes.vlines(TICKS, 0, height, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, height, color=BASELINE, linewidth=1.2, zorder=1)
    axes.vlines(rule, 0, height, color=SECONDARY, linewidth=0.8, linestyles=(0, (4, 3)), zorder=1)
    return axes


def _option(page: Page, canvas: Any, axes: Any, inputs: FigureInputs, top: float,
            option: str) -> None:  # fmt: skip
    """One option: its name, its dot, its change, and the number of weeks it was better in."""
    change, weeks = inputs.value(f"option_{option}"), inputs.value(f"option_{option}_weeks")
    passed = change >= inputs.value("min_improvement") and weeks >= inputs.value("min_weeks")
    page.text(MARGIN + 0.1, top + 0.03, inputs.word("ranker_options", option, "words"),
              size=SMALL_SIZE, bold=passed)  # fmt: skip
    colour = SYSTEM_COLOURS["lightgbm"]
    axes.scatter(change, top - HEAD + ROW / 2, s=DOT, color=colour if passed else SURFACE,
                 edgecolors=colour, linewidths=1.4, zorder=3)  # fmt: skip
    page.text(VALUES, top + 0.03, inputs.shown(f"option_{option}"), size=SMALL_SIZE, bold=passed,
              align="right")  # fmt: skip
    for week in range(int(inputs.value("rule_weeks"))):
        canvas.bar(WEEKS + week * (SWATCH + 0.04), SWATCH, width=SWATCH, bottom=top + 0.04,
                   align="edge", color=SECONDARY if week < weeks else SURFACE,
                   edgecolor=SECONDARY, linewidth=0.8)  # fmt: skip
