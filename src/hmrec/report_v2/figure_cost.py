"""The figure `cost`: the computed cost by stage, and the two bills against it (v2-s7-m2).

Machine time was billed as computed. The two other parts have nothing to do with each other: what
was billed and never computed, and what was computed and stands on no bill. So each has a mark of
its own.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    INK,
    MARGIN,
    OTHER,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    SWATCH,
    Page,
    square,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 2.05
PLOT = 4.4
HEAD = 0.24
ROW = 0.2
STAGES_BAR = 0.62  # of a row
BILL_ROW, BILL_BAR = 0.27, 0.17
BILL_HEAD = 0.66  # from the last stage to the first bar of the bills
BETWEEN_BILLS = 0.1
FOOT = 0.22

HIGHEST, TICKS = 72, (0, 20, 40, 60)  # USD
DASHES = (0, (2, 1.5))
NEVER_COMPUTED = "#bcbcbc"
# The stages, the dearest first.
STAGES = (("s6", "MLOps"), ("s4", "Ranking"), ("s2", "Recall"), ("s5", "Final test and Kaggle"),
          ("s3", "Pre-ranking"), ("s1", "Set-up, v1 measured again"),
          ("s7", "Clean-up"))  # fmt: skip
BILLS = (("first", "All before MLOps"), ("second", "MLOps"))
# The parts of the bills' bars, and how far each name stands from the one before it, in inches.
PARTS = (
    (OTHER, "machine time", 1.0),
    (INK, "fees of runs", 0.98),
    (SURFACE, "GPUs: on no bill", 1.2),
    (NEVER_COMPUTED, "storage etc., never computed", 0.0),
)
WIDEST_WITHOUT_VALUE = 5  # USD: a narrower part has no room for its value


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    stages_height = len(STAGES) * ROW
    bills_top = HEAD + stages_height + BILL_HEAD
    bills_height = len(BILLS) * 2 * BILL_ROW + (len(BILLS) - 1) * BETWEEN_BILLS
    page = Page(inputs.title, bills_top + bills_height + FOOT, inputs.note)
    page.text(MARGIN, 0.02, "Computed, by stage", size=SMALL_SIZE, bold=True)
    axes = _panel(page, HEAD, stages_height)
    for row, (stage, words) in enumerate(STAGES):
        middle = (row + 0.5) * ROW
        usd = inputs.value(f"usd_{stage}")
        axes.barh(middle, usd, height=STAGES_BAR * ROW, color=OTHER, linewidth=0, zorder=2)
        page.text(MARGIN + 0.1, HEAD + row * ROW + 0.04, words, size=SMALL_SIZE)
        _value(axes, usd, middle, inputs.shown(f"usd_{stage}"))
    page.text(MARGIN, bills_top - 0.25, "The two bills", size=SMALL_SIZE, bold=True)
    _legend(page, bills_top - 0.25)
    axes = _panel(page, bills_top, bills_height)
    axes.set_xticks(TICKS, [f"{tick} USD" if tick else f"{tick}" for tick in TICKS])
    top = 0.0
    for bill, words in BILLS:
        page.text(MARGIN + 0.1, bills_top + top + 0.07, words, size=SMALL_SIZE)
        _bill(page, axes, inputs, bills_top, top, bill)
        top += 2 * BILL_ROW + BETWEEN_BILLS
    return page


def _panel(page: Page, top: float, height: float) -> Any:
    """Axes in USD over rows in inches downwards."""
    axes = page.axes(LABELS, top, PLOT, height)
    axes.set_xlim(0, HIGHEST)
    axes.set_ylim(height, 0)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.vlines(TICKS, 0, height, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, height, color=BASELINE, linewidth=1.0, zorder=3)
    return axes


def _legend(page: Page, top: float) -> None:
    """The names of the parts of a bill's bar, in one line."""
    canvas = page.canvas()
    left = LABELS
    for colour, words, step in PARTS:
        if colour == SURFACE:
            canvas.bar(left, SWATCH, width=SWATCH, bottom=top, align="edge", color=SURFACE,
                       edgecolor=OTHER, linewidth=0.9, linestyle=DASHES)  # fmt: skip
        else:
            square(canvas, left, top, colour)
        page.text(left + 0.15, top + 0.005, words, size=SMALL_SIZE)
        left += step


def _value(axes: Any, end: float, middle: float, shown: str) -> None:
    """A value beside the end of its bar."""
    axes.annotate(shown, (end, middle), xytext=(4, -0.5), textcoords="offset points", va="center",
                  fontsize=SMALL_SIZE)  # fmt: skip


def _bill(page: Page, axes: Any, inputs: FigureInputs, panel_top: float, top: float,
          bill: str) -> None:  # fmt: skip
    """One bill: what was computed for its days, and what was billed for them."""
    # The pipeline runs' fees are on the second bill only.
    fees = {what: inputs.value(f"fees_{what}") if bill == "second" else 0.0
            for what in ("computed", "billed")}  # fmt: skip
    rows = (
        ("computed", (("machines_computed", OTHER), ("fees", INK), ("gpu_computed", SURFACE))),
        ("billed", (("machines_billed", OTHER), ("fees", INK), ("billed_never", NEVER_COMPUTED))),
    )
    for place, (what, parts) in enumerate(rows):
        middle = top + (place + 0.5) * BILL_ROW
        page.text(LABELS - 0.08, panel_top + top + place * BILL_ROW + 0.07, what, size=SMALL_SIZE,
                  colour=SECONDARY, align="right")  # fmt: skip
        left = 0.0
        for key, colour in parts:
            usd = fees[what] if key == "fees" else inputs.value(f"{key}_{bill}")
            axes.barh(middle, usd, height=BILL_BAR, left=left, color=colour,
                      edgecolor=OTHER if colour == SURFACE else colour, linewidth=0.9,
                      linestyle=DASHES if colour == SURFACE else "-", zorder=2)  # fmt: skip
            if usd > WIDEST_WITHOUT_VALUE:
                axes.text(left + usd / 2, middle, inputs.shown(f"{key}_{bill}"), ha="center",
                          va="center_baseline", fontsize=SMALL_SIZE,
                          color=SURFACE if colour == OTHER else INK, zorder=4)  # fmt: skip
            left += usd
        _value(axes, left, middle, inputs.shown(f"{what}_{bill}"))
