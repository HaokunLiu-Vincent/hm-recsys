"""The figure `steps`: from v1's ranker to the locked one, step by step (v2-s7-m2).

Each bar starts where the one before it ended, and zero is v1. So the heights of the steps can be
compared, and their sum is the last bar.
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
    WIDTH,
    Page,
    percents,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 0.86  # the names of the rows below the bars
COLUMNS = 6  # v1, the steps, and all of them together
COLUMN = (WIDTH - LABELS - MARGIN) / COLUMNS
BARS_TOP, BARS_HEIGHT = 0.04, 1.7
WORDS_TOP = BARS_TOP + BARS_HEIGHT + 0.08
CHOSEN_TOP = WORDS_TOP + 0.44
MAP_TOP = CHOSEN_TOP + 0.36
HEIGHT = MAP_TOP + 0.2
BAR = 0.54

TICKS = (0.0, 0.02, 0.04, 0.06)
HIGHEST = 0.069
# A step: its colour, the key of its change, the key of the gain against v1 after it, the key of
# its MAP@12, what it is, and who chose it.
STEPS = (
    ("lightgbm", "step_candidates", "gain_first_val", "map_first_val",
     "v2's candidates, the rest like v1", "the start"),
    ("lightgbm", "step_features", "gain_by_rule_val", "map_features_val",
     "features from recall channels", "the fixed rule"),
    ("lightgbm", "step_trees", "gain_lightgbm_val", "map_lightgbm_val", "more trees",
     "a person, after the results"),
    ("blend", "step_blend", "gain_blend_val", "map_blend_val", "the blend with DCNv2",
     "the rule; which DCNv2, a person"),
)  # fmt: skip


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT, inputs.note)
    axes = page.axes(LABELS, BARS_TOP, COLUMNS * COLUMN, BARS_HEIGHT)
    _frame(axes)
    _words(page, 0, "v1", "", inputs.shown("map_v1_val"))
    below = 0.0
    for place, (system, change, gain, score, what, chosen) in enumerate(STEPS, start=1):
        above = inputs.value(gain)
        _bar(axes, place, below, above, SYSTEM_COLOURS[system], inputs.shown(change))
        axes.hlines(above, place + 0.5 + BAR / COLUMN / 2, place + 1.5 - BAR / COLUMN / 2,
                    color=BASELINE, linewidth=0.8)  # fmt: skip
        _words(page, place, what, chosen, inputs.shown(score))
        below = above
    last = len(STEPS) + 1
    _bar(axes, last, 0.0, below, SYSTEM_COLOURS["blend"], inputs.shown("gain_blend_val"))
    _words(page, last, "v2 as it was locked", "", inputs.shown("map_blend_val"))
    for top, name in ((WORDS_TOP, "Step"), (CHOSEN_TOP, "Chosen by"), (MAP_TOP, "MAP@12")):
        page.text(MARGIN, top, name, size=SMALL_SIZE, bold=True)
    return page


def _frame(axes: Any) -> None:
    """The axis of changes; its zero is v1."""
    axes.set_xlim(0, COLUMNS)
    axes.set_ylim(0, HIGHEST)
    axes.set_xticks([])
    axes.set_yticks(TICKS, ["v1", *percents(TICKS[1:], signed=True)])
    axes.hlines(TICKS[1:], 0, COLUMNS, color=GRID, linewidth=0.6, zorder=0)
    axes.axhline(0, color=BASELINE, linewidth=1.2, zorder=3)


def _bar(axes: Any, place: int, below: float, above: float, colour: str, shown: str) -> None:
    """One bar between two changes against v1, with its value above it."""
    axes.bar(place + 0.5, above - below, width=BAR / COLUMN, bottom=below, color=colour,
             edgecolor=SURFACE, linewidth=0, zorder=2)  # fmt: skip
    axes.annotate(shown, (place + 0.5, above), xytext=(0, 3), textcoords="offset points",
                  ha="center", fontsize=SMALL_SIZE + 1, fontweight="bold",
                  bbox={"facecolor": SURFACE, "edgecolor": SURFACE, "pad": 0.6})  # fmt: skip


def _words(page: Page, place: int, what: str, chosen: str, score: str) -> None:
    """Below a bar: what the step is, who chose it, and its MAP@12."""
    middle = LABELS + (place + 0.5) * COLUMN
    for top, text, colour in ((WORDS_TOP, what, None), (CHOSEN_TOP, chosen, SECONDARY)):
        lines = "\n".join(page.wrapped(text, SMALL_SIZE, COLUMN - 0.06))
        if colour is None:
            page.text(middle, top, lines, size=SMALL_SIZE, align="center")
        else:
            page.text(middle, top, lines, size=SMALL_SIZE, colour=colour, align="center")
    page.text(middle, MAP_TOP, score, size=SMALL_SIZE, align="center")
