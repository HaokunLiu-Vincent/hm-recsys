"""The figure `predictions`: the ranges written down before the results, and the results (v2-s7-m2).

One row per range: a bar for what was expected and a dot for what came out.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    INK,
    MARGIN,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    SYSTEM_COLOURS,
    Page,
    percents,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
WHERE = 1.98  # where the column of weeks begins
LABELS = 2.92
PLOT = 2.22
EXPECTED = LABELS + PLOT + 0.96  # where the column of ranges ends
CAME = EXPECTED + 0.56
VERDICT = CAME + 0.08
HEAD = 0.24
ROW = 0.23
HEADING = 0.27
FOOT = 0.22

REACH = (-0.012, 0.072)
TICKS = (0.0, 0.02, 0.04, 0.06)
RANGE = 0.42  # the height of a range's bar, in rows
RANGE_COLOUR = "#d4d4d4"
DOT = 44  # points squared

# A block: its heading and its rows. A row: the system measured, against what, on which weeks, the
# key of its result, and the key of its range without the end.
BLOCKS = (
    ("Before the one evaluation of the test weeks", (
        ("lightgbm", "LightGBM against v1", "test weeks", "gain_lightgbm_test",
         "expected_lightgbm"),
        ("blend", "blend against LightGBM", "test weeks", "second_test", "expected_blend"),
    )),
    ("Before the two Kaggle submissions", (
        ("blend", "blend against v1", "Kaggle week", "gain_blend_kaggle", "expected_kaggle_v1"),
        ("blend", "blend against LightGBM", "Kaggle week", "second_kaggle",
         "expected_kaggle_lightgbm"),
    )),
    ("Before the longer candidate list was tried", (
        ("lightgbm", "LightGBM, longer list", "validation weeks", "depth_change_val",
         "expected_depth_val"),
        ("lightgbm", "LightGBM, longer list", "test weeks", "depth_change_test",
         "expected_depth_test"),
        ("lightgbm", "same, new articles only", "validation weeks", "depth_change_val_new",
         "expected_depth_val_new"),
        ("lightgbm", "same, new articles only", "test weeks", "depth_change_test_new",
         "expected_depth_test_new"),
    )),
)  # fmt: skip


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    height = HEAD + sum(HEADING + len(rows) * ROW for _, rows in BLOCKS)
    page = Page(inputs.title, height + FOOT, inputs.note)
    axes = page.axes(LABELS, HEAD, PLOT, height - HEAD)
    axes.set_xlim(*REACH)
    axes.set_ylim(height - HEAD, 0)
    axes.set_yticks([])
    axes.set_xticks(TICKS, percents(TICKS, signed=True))
    axes.vlines(TICKS, 0, height - HEAD, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, height - HEAD, color=BASELINE, linewidth=1.2, zorder=1)
    page.text(LABELS, 0.02, "Change of MAP@12", size=SMALL_SIZE, bold=True)
    page.text(EXPECTED, 0.02, "Expected", size=SMALL_SIZE, bold=True, align="right")
    page.text(CAME, 0.02, "Result", size=SMALL_SIZE, bold=True, align="right")
    top = HEAD
    for heading, rows in BLOCKS:
        page.text(MARGIN, top + 0.09, heading, size=SMALL_SIZE - 0.5, colour=SECONDARY)
        top += HEADING
        for row in rows:
            _range(page, axes, inputs, top, row)
            top += ROW
    return page


def _range(page: Page, axes: Any, inputs: FigureInputs, top: float,
           row: tuple[str, str, str, str, str]) -> None:  # fmt: skip
    """One range and its result, in the axes and in words."""
    system, what, weeks, result, expected = row
    low, high = inputs.value(f"{expected}_low"), inputs.value(f"{expected}_high")
    came = inputs.value(result)
    middle = top - HEAD + ROW / 2
    axes.barh(middle, high - low, height=RANGE * ROW, left=low, color=RANGE_COLOUR, linewidth=0,
              zorder=1)  # fmt: skip
    inside = low <= came <= high
    colour = SYSTEM_COLOURS[system]
    axes.scatter(came, middle, s=DOT, color=colour if inside else SURFACE, edgecolors=colour,
                 linewidths=1.6, zorder=3)  # fmt: skip
    line = top + 0.055
    page.text(MARGIN + 0.1, line, what, size=SMALL_SIZE)
    page.text(WHERE, line, weeks, size=SMALL_SIZE, colour=SECONDARY)
    page.text(EXPECTED, line, f"{inputs.shown(f'{expected}_low')} to"
              f" {inputs.shown(f'{expected}_high')}", size=SMALL_SIZE, align="right")  # fmt: skip
    page.text(CAME, line, inputs.shown(result), size=SMALL_SIZE, align="right")
    verdict = "inside" if inside else "above" if came > high else "below"
    page.text(VERDICT, line, verdict, size=SMALL_SIZE, bold=not inside,
              colour=SECONDARY if inside else INK)  # fmt: skip
