"""The figure `week_models`: one week's models, and the days each learned from (v2-s7-m3).

One row per model, over the days before the week that it predicts: the days of its training rows.
The two neural models of recall have a base and one update a week, the others are made anew. The
release beside them names all of them.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    PRERANKER,
    RECALL_RAMP,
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
LABELS = 1.72
PLOT = 3.62
RELEASE_LEFT = LABELS + PLOT + 0.32
RELEASE = WIDTH - MARGIN - RELEASE_LEFT
HEAD, ROW, FOOT = 0.24, 0.36, 0.22
BAR = 0.12  # the height of a bar
BAR_TOP = 0.17  # from the top of its row
FARTHEST = 302  # days before the week
SPACE = 1.4  # days left free between two updates
PADDING = 0.09
TINY = SMALL_SIZE - 0.8

UPDATED = (("Two-tower model", "tower_base_days"), ("Sequence model", "sequence_base_days"))
RANKERS = (("Pre-ranker", PRERANKER, None),
           ("LightGBM ranker", SYSTEM_COLOURS["lightgbm"], None),
           ("DCNv2", SYSTEM_COLOURS["dcnv2"], SYSTEM_HATCHES["dcnv2"]))  # fmt: skip
ROWS = len(UPDATED) + 1 + len(RANKERS)


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEAD + ROWS * ROW + FOOT, inputs.note)
    axes = _frame(page, inputs)
    page.text(MARGIN, 0.02, "Model", size=SMALL_SIZE, bold=True)
    page.text(LABELS, 0.02, "The days of its training rows", size=SMALL_SIZE, bold=True)
    for row, (name, base) in enumerate(UPDATED):
        _name(page, row, name, "one update every week")
        _updated(page, axes, inputs, row, base)
    row = len(UPDATED)
    _name(page, row, "Matrix factorisation", "fitted again every week")
    days = inputs.value("factor_days")
    _bar(axes, row, days, 0, RECALL_RAMP[1])
    _beside(page, row, days, f"{inputs.shown('factor_days')} days")
    for row, (name, colour, hatch) in enumerate(RANKERS, start=len(UPDATED) + 1):
        _name(page, row, name, "trained again every week")
        days = inputs.value("window_days")
        _bar(axes, row, days, 0, colour, hatch)
        _beside(page, row, days, f"{inputs.shown('window_weeks')} weeks of lists")
    _release(page, inputs)
    return page


def _frame(page: Page, inputs: FigureInputs) -> Any:
    """The axis of days, which ends at the first day of the week, with a line at three days.

    The line where the rankers' rows begin runs beside their bars only.
    """
    axes = page.axes(LABELS, HEAD, PLOT, ROWS * ROW)
    axes.set_xlim(FARTHEST, 0)
    axes.set_ylim(ROWS, 0)
    axes.set_xticks([])
    axes.set_yticks([])
    marks = ((inputs.value("update_days"), 0, "day_recall_first", "center"),
             (inputs.value("window_days"), ROWS - len(RANKERS), "day_test_first", "right"),
             (0, 0, "day_kaggle", "left"))  # fmt: skip
    for days, first_row, key, align in marks:
        axes.vlines(days, first_row, ROWS, color=BASELINE if days == 0 else GRID, linewidth=1.0,
                    zorder=0, clip_on=False)  # fmt: skip
        page.text(_place(days), HEAD + ROWS * ROW + 0.05, inputs.shown(key), size=TINY,
                  colour=SECONDARY, align=align)  # fmt: skip
    return axes


def _place(days: float) -> float:
    """Where a day stands on the page, in inches from its left edge."""
    return LABELS + PLOT * (1 - days / FARTHEST)


def _name(page: Page, row: int, name: str, every_week: str) -> None:
    """A model, and what happens to it every week."""
    page.text(MARGIN, HEAD + row * ROW + 0.05, name, size=SMALL_SIZE)
    page.text(MARGIN, HEAD + row * ROW + 0.18, every_week, size=TINY, colour=SECONDARY)


def _bar(axes: Any, row: int, start: float, end: float, colour: str,
         hatch: str | None = None) -> None:  # fmt: skip
    """The days from `start` to `end` before the week, as a bar in a model's row."""
    axes.barh(row + BAR_TOP / ROW, start - end, height=BAR / ROW, left=end, align="edge",
              color=colour, edgecolor=SURFACE, linewidth=0, hatch=hatch, zorder=2)  # fmt: skip


def _beside(page: Page, row: int, days: float, text: str) -> None:
    """A text to the left of a bar that begins `days` before the week."""
    page.text(_place(days) - 0.06, HEAD + row * ROW + BAR_TOP + 0.01, text, size=TINY,
              align="right")  # fmt: skip


def _updated(page: Page, axes: Any, inputs: FigureInputs, row: int, base: str) -> None:
    """The base of a neural model and its weekly updates; the last one is this week's."""
    updates, all_days = int(inputs.value("chain_updates")), inputs.value("update_days")
    week = all_days / updates
    _bar(axes, row, all_days + inputs.value(base), all_days + SPACE, RECALL_RAMP[0])
    for place in range(updates):
        begin = all_days - place * week
        last = place == updates - 1
        _bar(axes, row, begin, begin - week + (0 if last else SPACE), RECALL_RAMP[2 if last else 1])
    top = HEAD + row * ROW + 0.04
    page.text(_place(all_days + inputs.value(base)), top, f"the base: {inputs.shown(base)} days",
              size=TINY)  # fmt: skip
    page.text(_place(0) - 0.02, top, f"{inputs.shown('chain_updates')} weekly updates", size=TINY,
              align="right")  # fmt: skip


def _release(page: Page, inputs: FigureInputs) -> None:
    """The release beside all rows: what it names, and where the next week goes on."""
    canvas = page.canvas()
    top, bottom = HEAD, HEAD + ROWS * ROW
    for row in range(ROWS):
        middle = HEAD + row * ROW + BAR_TOP + BAR / 2
        canvas.annotate("", xy=(RELEASE_LEFT - 0.02, middle), xytext=(_place(0) + 0.05, middle),
                        arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 0.8,
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})  # fmt: skip
    canvas.fill_between((RELEASE_LEFT, RELEASE_LEFT + RELEASE), top, bottom, color=WASH,
                        linewidth=0)  # fmt: skip
    page.text(RELEASE_LEFT, 0.02, "The week's release", size=SMALL_SIZE, bold=True)
    width = RELEASE - 2 * PADDING
    parts = (f"It names each of the {inputs.shown('models_a_week')} by its hash, and with them the"
             " training rows, the lists and the serving files.",
             f"The next week's updates start from the {inputs.shown('models_updated')} updated"
             " models that it names.")  # fmt: skip
    first, second = ("\n".join(page.wrapped(part, SMALL_SIZE, width)) for part in parts)
    page.text(RELEASE_LEFT + PADDING, top + 0.09, first, size=SMALL_SIZE)
    page.text(RELEASE_LEFT + PADDING, top + (bottom - top) * 0.62, second, size=SMALL_SIZE)
