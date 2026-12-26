"""The figure `dcnv2`: every form of DCNv2 against the LightGBM ranker (v2-s7-m2).

One row per form and one dot per training seed, so that the noise between trainings can be
compared with the differences between forms.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    INK,
    MARGIN,
    SMALL_SIZE,
    SURFACE,
    SYSTEM_COLOURS,
    Page,
    percents,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 2.66
PLOT = 2.98
SCORES = LABELS + PLOT + 0.7  # where the column of MAP@12 ends
CHANGES = SCORES + 0.66
HEAD = 0.36
ROW = 0.215
FOOT = 0.22

REACH = (-0.047, 0.006)
TICKS = (-0.04, -0.03, -0.02, -0.01, 0.0)
DOT = 30  # points squared
MEAN = 0.3  # half the height of the mark of a mean, in rows
# The LightGBM ranker's three seeds; the first is the one that serves.
LIGHTGBM_SEEDS = ("map_lightgbm_val", "map_lightgbm_val_s43", "map_lightgbm_val_s44")


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    forms = inputs.items("dcn_forms")
    rows = len(forms) + 1
    page = Page(inputs.title, HEAD + rows * ROW + FOOT, inputs.note)
    axes = page.axes(LABELS, HEAD, PLOT, rows * ROW)
    level = inputs.value("map_lightgbm_val_mean")
    lightgbm = [inputs.value(key) / level - 1 for key in LIGHTGBM_SEEDS]
    _frame(axes, rows, lightgbm)
    _head(page)
    _row(page, axes, 0, "LightGBM, the locked ranker", lightgbm, 0.0, SYSTEM_COLOURS["lightgbm"])
    page.text(SCORES, HEAD + 0.05, inputs.shown("map_lightgbm_val_mean"), size=SMALL_SIZE,
              align="right")  # fmt: skip
    for row, form in enumerate(forms, start=1):
        key = inputs.word("dcn_forms", form, "key")
        seeds = [inputs.value(f"{key}_{seed}") / level - 1 for seed in inputs.items("seeds")]
        _row(page, axes, row, f"DCNv2, {inputs.word('dcn_forms', form, 'words')}", seeds,
             inputs.value(key) / level - 1, SYSTEM_COLOURS["dcnv2"])  # fmt: skip
        top = HEAD + row * ROW + 0.05
        page.text(SCORES, top, inputs.shown(key), size=SMALL_SIZE, align="right")
        page.text(CHANGES, top, inputs.shown(f"against_lightgbm_{form}"), size=SMALL_SIZE,
                  align="right")  # fmt: skip
    return page


def _frame(axes: Any, rows: int, lightgbm: list[float]) -> None:
    """The axis of changes, and the range of LightGBM's seeds through all rows."""
    axes.set_xlim(*REACH)
    axes.set_ylim(rows, 0)
    axes.set_yticks([])
    axes.set_xticks(TICKS, percents(TICKS, signed=True))
    axes.vlines(TICKS, 0, rows, color=GRID, linewidth=0.6, zorder=0)
    axes.fill_betweenx((0, rows), min(lightgbm), max(lightgbm), color=SYSTEM_COLOURS["lightgbm"],
                       alpha=0.18, linewidth=0, zorder=0)  # fmt: skip
    axes.vlines(0, 0, rows, color=BASELINE, linewidth=1.2, zorder=1)


def _head(page: Page) -> None:
    """The names of the columns."""
    page.text(MARGIN, 0.13, "Ranker", size=SMALL_SIZE, bold=True)
    page.text(LABELS, 0.13, "MAP@12 against LightGBM", size=SMALL_SIZE, bold=True)
    page.text(SCORES, 0.13, "MAP@12", size=SMALL_SIZE, bold=True, align="right")
    page.text(CHANGES, 0.13, "Change", size=SMALL_SIZE, bold=True, align="right")
    page.text(CHANGES, 0.0, "means of the seeds", size=SMALL_SIZE - 0.5, align="right")


def _row(page: Page, axes: Any, row: int, words: str, seeds: list[float], mean: float,
         colour: str) -> None:  # fmt: skip
    """One ranker: its name, a dot per seed and a line at their mean."""
    page.text(MARGIN, HEAD + row * ROW + 0.05, words, size=SMALL_SIZE)
    middle = row + 0.5
    axes.vlines(mean, middle - MEAN, middle + MEAN, color=INK, linewidth=1.4, zorder=2)
    axes.scatter(seeds, [middle] * len(seeds), s=DOT, color=colour, edgecolors=SURFACE,
                 linewidths=0.9, zorder=3)  # fmt: skip
