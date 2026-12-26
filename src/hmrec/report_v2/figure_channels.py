"""The figure `channels_alone`: what each of the twelve recall channels finds by itself (v2-s7-m2).

One row per channel, the best first, with a dot for each length of its list. Three channels run out
of articles before the longest list; their last dot is at the longest list they can fill.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    RECALL_RAMP,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LABELS = 2.35  # the width of the channels' names
PLOT = 2.86
VALUES = LABELS + PLOT + 0.54  # where the column of values ends
ROLES = VALUES + 0.2
HEAD = 0.42
ROW = 0.235
FOOT = 0.5

LENGTHS = ("at100", "at300", "last")
LENGTH_NAMES = ("k_first", "k_second", "k_last")
TICKS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
FARTHEST = 0.62
DOT = 34  # points squared
RUNS_OUT = "*"


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    channels = inputs.items("channels")
    page = Page(inputs.title, HEAD + len(channels) * ROW + FOOT)
    axes = page.axes(LABELS, HEAD, PLOT, len(channels) * ROW)
    _frame(axes, len(channels))
    for row, channel in enumerate(channels):
        _dots(axes, row, [inputs.value(f"recall_{channel}_{length}") for length in LENGTHS])
        _words(page, inputs, row, channel)
    _head(page, inputs)
    note = (f"{RUNS_OUT} runs out of articles before {inputs.shown('k_last')} candidates: its last"
            " dot is all it finds.")  # fmt: skip
    page.text(MARGIN, HEAD + len(channels) * ROW + 0.25, note, size=SMALL_SIZE, colour=SECONDARY)
    return page


def _frame(axes: Any, rows: int) -> None:
    """The axis of shares and its grid."""
    axes.set_xlim(0, FARTHEST)
    axes.set_ylim(rows, 0)
    axes.set_yticks([])
    axes.set_xticks(TICKS, [f"{tick * 100:.0f}%" for tick in TICKS])
    axes.vlines(TICKS[1:], 0, rows, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, rows, color=BASELINE, linewidth=1.0, zorder=0)


def _dots(axes: Any, row: int, shares: list[float]) -> None:
    """One channel: a dot per length of the list, from light to dark, joined by a line."""
    middle = row + 0.5
    axes.plot((shares[0], shares[-1]), (middle, middle), color=BASELINE, linewidth=1.5, zorder=1)
    for share, colour in zip(shares, RECALL_RAMP, strict=True):
        axes.scatter(share, middle, s=DOT, color=colour, edgecolors=SURFACE, linewidths=0.9,
                     zorder=2, clip_on=False)  # fmt: skip


def _words(page: Page, inputs: FigureInputs, row: int, channel: str) -> None:
    """A channel's name, what it finds with the longest list, and what became of it."""
    top = HEAD + row * ROW + 0.06
    runs_out = inputs.word("channels", channel, "last") != inputs.word("channels", "r6", "last")
    name = inputs.word("channels", channel, "words") + (f" {RUNS_OUT}" if runs_out else "")
    page.text(MARGIN, top, name, size=SMALL_SIZE + 0.5)
    page.text(LABELS - 0.1, top, channel.upper(), size=SMALL_SIZE, colour=SECONDARY, align="right")
    page.text(VALUES, top, inputs.shown(f"recall_{channel}_last"), size=SMALL_SIZE + 0.5,
              align="right")  # fmt: skip
    role = inputs.word("channels", channel, "role")
    if role == "places":
        page.text(ROLES, top, f"up to {inputs.shown(f'places_{channel}')}", size=SMALL_SIZE + 0.5)
    else:
        page.text(ROLES, top, {"feature": "features only", "out": "left out"}[role],
                  size=SMALL_SIZE + 0.5, colour=SECONDARY)  # fmt: skip


def _head(page: Page, inputs: FigureInputs) -> None:
    """The names of the columns, and the legend of the dots."""
    page.text(MARGIN, 0.06, "Channel", size=SMALL_SIZE, bold=True)
    within = f"Within\n{inputs.shown('k_last')}"
    page.text(VALUES, 0.06, within, size=SMALL_SIZE, bold=True, align="right")
    page.text(ROLES, 0.06, "Candidates in the\nserved system", size=SMALL_SIZE, bold=True)
    page.text(
        LABELS, 0.06, "Purchases found, by candidates per customer", size=SMALL_SIZE, bold=True
    )
    legend = page.axes(LABELS, 0.2, PLOT, 0.16)
    legend.set_xlim(0, PLOT)
    legend.set_ylim(0, 1)
    legend.set_xticks([])
    legend.set_yticks([])
    for place, (key, colour) in enumerate(zip(LENGTH_NAMES, RECALL_RAMP, strict=True)):
        left = 0.05 + place * 0.62
        legend.scatter(left, 0.5, s=DOT, color=colour, linewidths=0, clip_on=False)
        page.text(LABELS + left + 0.1, 0.236, inputs.shown(key), size=SMALL_SIZE, colour=SECONDARY)
