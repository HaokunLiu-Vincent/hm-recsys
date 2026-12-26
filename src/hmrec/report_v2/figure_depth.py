"""The figure `depth`: what a longer candidate list holds, and what is kept of it (v2-s7-m2)."""

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    PRERANKER,
    RECALL_RAMP,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    Page,
    percents,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
PLOT_LEFT, PLOT_TOP, PLOT_WIDTH, PLOT_HEIGHT = 0.5, 0.06, 4.45, 1.95
HEIGHT = PLOT_TOP + PLOT_HEIGHT + 0.42
NAMES = PLOT_LEFT + PLOT_WIDTH + 0.12

TICKS = (0.0, 0.2, 0.4, 0.6)
HIGHEST = 0.65
SHORTEST, LONGEST = 730, 1530  # candidates: the ends of the axis
# A line: the key of its numbers, its colour and its name.
LINES = (
    ("held", RECALL_RAMP[1], "in the candidate list"),
    ("kept", PRERANKER, "still there after"),
)


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT, inputs.note)
    axes = page.axes(PLOT_LEFT, PLOT_TOP, PLOT_WIDTH, PLOT_HEIGHT)
    depths = inputs.items("depths")
    lengths = [int(inputs.word("depths", depth, "row")) for depth in depths]
    axes.set_xlim(SHORTEST, LONGEST)
    axes.set_ylim(0, HIGHEST)
    axes.set_xticks(lengths, [f"{length:,}" for length in lengths])
    axes.set_yticks(TICKS, percents(TICKS))
    axes.hlines(TICKS[1:], SHORTEST, LONGEST, color=GRID, linewidth=0.6, zorder=0)
    axes.axhline(0, color=BASELINE, linewidth=1.0, zorder=1)
    for key, colour, name in LINES:
        shares = [inputs.value(f"{key}_{depth}") for depth in depths]
        axes.plot(lengths, shares, color=colour, linewidth=2, zorder=2)
        axes.scatter(lengths, shares, s=42, color=colour, edgecolors=SURFACE, linewidths=1.2,
                     zorder=3, clip_on=False)  # fmt: skip
        for length, share, depth in zip(lengths, shares, depths, strict=True):
            axes.annotate(inputs.shown(f"{key}_{depth}"), (length, share), xytext=(0, 7),
                          textcoords="offset points", ha="center", fontsize=SMALL_SIZE)  # fmt: skip
        words = name if key == "held" else f"{name} the\ncut to {inputs.shown('cut_served')}"
        page.text(NAMES, PLOT_TOP + PLOT_HEIGHT * (1 - shares[-1] / HIGHEST) - 0.05, words,
                  bold=True)  # fmt: skip
    page.text(PLOT_LEFT + PLOT_WIDTH / 2, PLOT_TOP + PLOT_HEIGHT + 0.24,
              "Candidates per customer, before the cut", size=SMALL_SIZE, colour=SECONDARY,
              align="center")  # fmt: skip
    return page
