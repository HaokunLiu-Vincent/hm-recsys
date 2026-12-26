"""The figure `weeks`: the weeks at the end of the data, and what each was used for (v2-s7-m2).

One bar per week, as high as the number of customers who bought in it. Filled weeks are the ones
on which something was chosen. Below them, what a prediction of the first test week may use.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    INK,
    MARGIN,
    OTHER,
    PRERANKER,
    RECALL_RAMP,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    WIDTH,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches.
LEFT = 0.62
COLUMN, LAST_COLUMN = 0.353, 0.56
GAP = 0.06  # between two groups of weeks
BAR = 0.305
NAMES_TOP, PURPOSE_TOP = 0.02, 0.17
BASE = 1.52  # the line on which the bars stand
FULL = 0.92  # the height of a bar at MOST customers
DATES_TOP = BASE + 0.05
HISTORY, WINDOW = BASE + 0.4, BASE + 0.72  # the two lines below the weeks
HEIGHT = WINDOW + 0.2
MOST = 125_000
TINY = SMALL_SIZE - 1.5

# Group: its name, what was chosen on it, its weeks, the end of the key of a week's customers, and
# its colour. The test weeks have none, because nothing was chosen on them.
GROUPS = (
    ("Recall weeks", "the channels and their places", ("d1", "d2", "d3", "d4"), "_recall",
     RECALL_RAMP[1]),
    ("Pre-ranking weeks", "the pre-ranker and how long its list is", ("f1", "f2", "f3", "f4"),
     "_prerank", PRERANKER),
    ("Validation weeks", "the two rankers and their blend", ("v1", "v2", "v3", "v4"), "_val",
     OTHER),
    ("Test weeks", "nothing: one evaluation, after everything was locked",
     ("t1", "t2", "t3", "t4"), "", SURFACE),
)  # fmt: skip


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT, inputs.note)
    canvas = page.canvas()
    canvas.hlines(BASE, LEFT - 0.04, WIDTH - MARGIN, color=BASELINE, linewidth=1.0)
    page.text(MARGIN, PURPOSE_TOP, "Chosen\nhere", size=TINY + 0.5, colour=SECONDARY)
    left = LEFT
    for name, purpose, weeks, ending, colour in GROUPS:
        width = len(weeks) * COLUMN
        page.text(left, NAMES_TOP, name, size=SMALL_SIZE, bold=True)
        lines = "\n".join(page.wrapped(purpose, TINY + 0.5, width))
        page.text(left, PURPOSE_TOP, lines, size=TINY + 0.5, colour=SECONDARY)
        for place, week in enumerate(weeks):
            _week(page, canvas, inputs, left + place * COLUMN, week, ending, colour)
        left += width + GAP
    _kaggle(page, inputs, left)
    _what_it_may_use(page, canvas, inputs, test_left=left - GAP - len(GROUPS[-1][2]) * COLUMN)
    return page


def _week(page: Page, canvas: Any, inputs: FigureInputs, left: float, week: str, ending: str,
          colour: str) -> None:  # fmt: skip
    """One week: its bar, the number of customers above it and its first day below it."""
    key = f"customers_{week}{ending}"
    height = inputs.value(key) / MOST * FULL
    canvas.bar(left, -height, width=BAR, bottom=BASE, align="edge", color=colour,
               edgecolor=INK if colour == SURFACE else colour, linewidth=0.8)  # fmt: skip
    middle = left + BAR / 2
    page.text(middle, BASE - height - 0.12, inputs.shown(key), size=TINY, align="center")
    page.text(middle, DATES_TOP, _day(inputs, week), size=TINY, colour=SECONDARY, align="center")


def _day(inputs: FigureInputs, week: str) -> str:
    """The first day of a week without its year: every week here is of one year."""
    return inputs.shown(f"day_{week}").rsplit(" ", 1)[0]


def _kaggle(page: Page, inputs: FigureInputs, left: float) -> None:
    """The Kaggle week, for which nobody but Kaggle knows who bought."""
    middle = left + LAST_COLUMN / 2
    page.text(middle, NAMES_TOP, "Kaggle", size=SMALL_SIZE, bold=True, align="center")
    page.text(middle, PURPOSE_TOP, "nothing:\nlate\nsubmissions", size=TINY + 0.5,
              colour=SECONDARY, align="center")  # fmt: skip
    page.text(middle, BASE - 0.36, "buyers\nnot\nknown", size=TINY, colour=SECONDARY,
              align="center")  # fmt: skip
    page.text(middle, DATES_TOP, _day(inputs, "kaggle"), size=TINY, colour=SECONDARY,
              align="center")  # fmt: skip


def _what_it_may_use(page: Page, canvas: Any, inputs: FigureInputs, test_left: float) -> None:
    """Two lines that end at the first test week: its history, and the weeks its models saw."""
    end = test_left - 0.03
    window_left = end - len(GROUPS[2][2]) * COLUMN - GAP + 0.03
    canvas.annotate("", xy=(MARGIN, HISTORY), xytext=(end, HISTORY),
                    arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.0, "shrinkA": 0,
                                "shrinkB": 0, "mutation_scale": 7})  # fmt: skip
    canvas.hlines(WINDOW, window_left, end, color=INK, linewidth=1.0)
    for line, start in ((HISTORY, None), (WINDOW, window_left)):
        canvas.vlines([end] if start is None else [start, end], line - 0.04, line + 0.04, color=INK,
                      linewidth=1.0)  # fmt: skip
    day = inputs.shown("day_data_first")
    page.text(end, HISTORY + 0.05, f"A prediction of the first test week may use every purchase"
              f" before its first day, back to {day}", size=SMALL_SIZE - 0.5,
              align="right")  # fmt: skip
    page.text(end, WINDOW + 0.05, f"The pre-ranker and the rankers learn from the"
              f" {inputs.shown('window_weeks')} weeks before it", size=SMALL_SIZE - 0.5,
              align="right")  # fmt: skip
