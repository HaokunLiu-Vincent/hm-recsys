"""The figure `system`: the served system from the candidates to the twelve articles (v2-s7-m2).

The steps from left to right. Below each: how the list gets shorter, how much of next week's
purchases it still holds, and what is made anew every week. The channels that give features and no
candidates stand in the first box, too.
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
    SYSTEM_COLOURS,
    SYSTEM_HATCHES,
    TEXT_SIZE,
    WASH,
    WIDTH,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches: the left edge and the width of each step, with room for an arrow between two.
RECALL, PRERANKING, RANKING, BLEND = (MARGIN, 2.08), (2.5, 1.22), (4.02, 1.36), (5.68, 1.4)
STEPS = (RECALL, PRERANKING, RANKING, BLEND)
INTRO_TOP = 0.02
NAMES_TOP = 0.28
BOX_TOP, BOX_HEIGHT = 0.5, 1.64
LIST_TOP = BOX_TOP + BOX_HEIGHT + 0.16
SHARE_TOP = LIST_TOP + 0.5
WEEKLY_TOP = SHARE_TOP + 0.56
HEIGHT = WEEKLY_TOP + 0.8
LINE = 0.185
PADDING = 0.09
SWATCH = 0.095
SHARE_BAR = 0.09
ARROW = "\N{RIGHTWARDS ARROW}"

# The channels that give candidates in the served system, the largest first, and those that give
# only features.
CHANNELS = ("r6", "r2", "r3", "r5", "r7")
FEATURES_ONLY = ("r12", "r4", "r1", "r11")


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT)
    canvas = page.canvas()
    page.text(MARGIN, INTRO_TOP, "Everything is computed from purchases before the first day of the"
              " week that is predicted.", size=SMALL_SIZE, colour=SECONDARY)  # fmt: skip
    for (left, width), name in zip(
        STEPS, ("Recall", "Pre-ranking", "Ranking", "Blend"), strict=True
    ):
        page.text(left, NAMES_TOP, name, size=TEXT_SIZE + 1, bold=True)
        canvas.fill_between((left, left + width), BOX_TOP, BOX_TOP + BOX_HEIGHT, color=WASH,
                            linewidth=0)  # fmt: skip
    for (left, width), (next_left, _) in zip(STEPS, STEPS[1:], strict=False):
        _arrow(canvas, left + width + 0.04, next_left - 0.04)
    _recall(page, inputs)
    _preranking(page, inputs)
    _ranking(page, canvas, inputs)
    _blend(page, canvas)
    _list_length(page, canvas, inputs)
    _shares(page, canvas, inputs)
    _weekly(page, canvas, inputs)
    return page


def _arrow(canvas: Any, start: float, end: float) -> None:
    """An arrow from one step to the next, at half the boxes' height."""
    middle = BOX_TOP + BOX_HEIGHT / 2
    canvas.annotate("", xy=(end, middle), xytext=(start, middle),
                    arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1.2,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9})  # fmt: skip


def _recall(page: Page, inputs: FigureInputs) -> None:
    """The channels with the most candidates each may give, and the channels without any."""
    left, width = RECALL
    page.text(left + width - PADDING, BOX_TOP + PADDING, "candidates at most",
              size=SMALL_SIZE - 1, colour=SECONDARY, align="right")  # fmt: skip
    first = BOX_TOP + PADDING + LINE * 0.9
    for row, channel in enumerate(CHANNELS):
        top = first + row * LINE
        page.text(left + PADDING, top, inputs.word("channels", channel, "words"), size=SMALL_SIZE)
        page.text(left + width - PADDING, top, inputs.shown(f"places_{channel}"), size=SMALL_SIZE,
                  align="right")  # fmt: skip
    names = [inputs.word("channels", channel, "words") for channel in FEATURES_ONLY]
    others = page.wrapped("features only: " + ", ".join(names), SMALL_SIZE - 1,
                          width - 2 * PADDING)  # fmt: skip
    page.text(left + PADDING, first + (len(CHANNELS) + 0.25) * LINE, "\n".join(others),
              size=SMALL_SIZE - 1, colour=SECONDARY)  # fmt: skip


def _preranking(page: Page, inputs: FigureInputs) -> None:
    """The model that cuts the list."""
    left, _ = PRERANKING
    lines = ("LightGBM", f"{inputs.shown('prerank_trees')} trees",
             f"{inputs.shown('prerank_features')} features",
             f"keeps the best {inputs.shown('cut_served')}")  # fmt: skip
    for row, line in enumerate(lines):
        page.text(left + PADDING, BOX_TOP + PADDING + row * LINE, line, size=SMALL_SIZE,
                  bold=row == 0)  # fmt: skip


def _ranking(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The two models that score what is left."""
    left, _ = RANKING
    models = (("lightgbm", "LightGBM", f"{inputs.shown('ranker_trees')} trees"),
              ("dcnv2", "DCNv2", "a neural network"))  # fmt: skip
    for place, (system, name, what) in enumerate(models):
        top = BOX_TOP + PADDING + place * 2.2 * LINE
        _swatch(canvas, left + PADDING, top, system)
        page.text(left + PADDING + 0.15, top, name, size=SMALL_SIZE, bold=True)
        page.text(left + PADDING + 0.15, top + LINE * 0.95, what, size=SMALL_SIZE)
    page.text(left + PADDING, BOX_TOP + PADDING + 4.6 * LINE,
              f"both on the same {inputs.shown('ranker_features')}\nfeatures",
              size=SMALL_SIZE)  # fmt: skip


def _blend(page: Page, canvas: Any) -> None:
    """How the two scores become one."""
    left, width = BLEND
    _swatch(canvas, left + PADDING, BOX_TOP + PADDING, "blend")
    page.text(left + PADDING + 0.15, BOX_TOP + PADDING, "Mean of both", size=SMALL_SIZE, bold=True)
    lines = page.wrapped("each score first standardised over one customer's articles", SMALL_SIZE,
                         width - 2 * PADDING - 0.15)  # fmt: skip
    for row, line in enumerate(lines, start=1):
        page.text(left + PADDING + 0.15, BOX_TOP + PADDING + row * LINE * 0.95, line,
                  size=SMALL_SIZE)  # fmt: skip


def _swatch(canvas: Any, left: float, top: float, system: str) -> None:
    """A square in the colour of a system."""
    canvas.bar(left, SWATCH, width=SWATCH, bottom=top - 0.005, align="edge",
               color=SYSTEM_COLOURS[system], edgecolor=SURFACE, linewidth=0,
               hatch=SYSTEM_HATCHES.get(system))  # fmt: skip


def _band(page: Page, canvas: Any, top: float, heading: str) -> None:
    """A line across the page with the name of what stands below it."""
    canvas.hlines(top, MARGIN, WIDTH - MARGIN, color=BASELINE, linewidth=0.6)
    page.text(MARGIN, top + 0.05, heading, size=SMALL_SIZE - 0.5, colour=SECONDARY)


def _list_length(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """How each step shortens the list of one customer."""
    _band(page, canvas, LIST_TOP, "Articles per customer")
    kept, articles = inputs.shown("cut_served"), inputs.shown("articles")
    candidates = inputs.shown("candidates_test")
    texts = (f"{articles} {ARROW} {candidates}", f"{candidates} {ARROW} {kept}", kept,
             f"{kept} {ARROW} {inputs.shown('top_k')}")  # fmt: skip
    for (left, _), text in zip(STEPS, texts, strict=True):
        page.text(left, LIST_TOP + 0.2, text, size=TEXT_SIZE + 1, bold=True)


def _shares(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """How much of the week's purchases the list still holds after each step."""
    _band(
        page, canvas, SHARE_TOP, "Share of a customer's purchases of the week that the list holds"
    )
    top = SHARE_TOP + 0.22
    for (left, width), key in ((RECALL, "recall_union_test"), (PRERANKING, "recall_panel_test")):
        canvas.barh(top, width, height=SHARE_BAR, left=left, align="edge", color=GRID, linewidth=0)
        canvas.barh(top, width * inputs.value(key), height=SHARE_BAR, left=left, align="edge",
                    color=RECALL_RAMP[1], linewidth=0)  # fmt: skip
        page.text(left, top + 0.13, inputs.shown(key), size=TEXT_SIZE, bold=True)
    page.text(RANKING[0], top + 0.13, "unchanged", size=SMALL_SIZE, colour=SECONDARY)
    page.text(BLEND[0], top - 0.02, "MAP@12", size=SMALL_SIZE)
    page.text(BLEND[0], top + 0.13, inputs.shown("map_blend_test"), size=TEXT_SIZE, bold=True)


def _weekly(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """What is made anew every week."""
    _band(page, canvas, WEEKLY_TOP, "Every week")
    weeks = inputs.shown("window_weeks")
    texts = ("Both neural models learn the past week, matrix factorisation is fitted again, the"
             " rest is computed again", f"Trained again on the {weeks} weeks before",
             f"Both trained again on the {weeks} weeks before", "Fixed, equal weights")  # fmt: skip
    for (left, width), text in zip(STEPS, texts, strict=True):
        lines = "\n".join(page.wrapped(text, SMALL_SIZE, width))
        page.text(left, WEEKLY_TOP + 0.21, lines, size=SMALL_SIZE)
