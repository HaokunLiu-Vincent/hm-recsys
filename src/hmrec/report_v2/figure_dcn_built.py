"""The figure `dcnv2_built`: the locked DCNv2, from its features to one score (v2-s7-m3).

From left to right: the two kinds of features become one input, two branches read all of it (the
bracket beside it), and one layer joins them. The input runs above the cross layers and goes into
each of them again: that is what makes them cross layers. Below each part stand the parameters
that it holds.
"""

from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    MARGIN,
    SECONDARY,
    SMALL_SIZE,
    SURFACE,
    SYSTEM_COLOURS,
    TEXT_SIZE,
    WASH,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs

# Inches: the left edge and the width of each part, with room for arrows between two.
FEATURES, INPUT, BRANCH, OUTPUT = (MARGIN, 1.68), (2.12, 0.5), (3.06, 2.74), (6.14, 0.94)
BRACKET = INPUT[0] + INPUT[1] + 0.08  # where the bracket around the whole input stands
CROSS_GAP, DEEP_GAP = 0.27, 0.3
CROSS_TOP, CROSS_HEIGHT = 0.52, 0.46
DEEP_TOP, DEEP_HEIGHT = 1.62, 0.56
BOTTOM = DEEP_TOP + DEEP_HEIGHT
INPUT_TOP = 0.33
AGAIN = 0.38  # the line of the input above the cross layers
HEIGHT = BOTTOM + 0.22
PADDING = 0.08
LINE = 0.15
TINY = SMALL_SIZE - 0.8


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    page = Page(inputs.title, HEIGHT, inputs.note)
    canvas = page.canvas()
    _features(page, canvas, inputs)
    _input(page, canvas, inputs)
    _cross(page, canvas, inputs)
    _deep(page, canvas, inputs)
    _output(page, canvas, inputs)
    return page


def _box(canvas: Any, left: float, top: float, width: float, height: float,
         colour: str = WASH) -> None:  # fmt: skip
    """A filled box."""
    canvas.fill_between((left, left + width), top, top + height, color=colour, linewidth=0)


def _arrow(canvas: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    """An arrow between two points of the page."""
    canvas.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1.0,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})  # fmt: skip


def _parameters(page: Page, inputs: FigureInputs, left: float, top: float, key: str) -> None:
    """How many parameters a part holds, below it."""
    page.text(left, top, f"{inputs.shown(key)} parameters", size=TINY, colour=SECONDARY)


def _features(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The two kinds of features, and what is done to each."""
    left, width = FEATURES
    page.text(left, 0.02, "Features", size=TEXT_SIZE, bold=True)
    kinds = (
        (CROSS_TOP, f"Numbers: {inputs.shown('dcn_values')} features",
         f"standardised, cut at \N{PLUS-MINUS SIGN}{inputs.shown('dcn_clip')}; each with a flag"
         " for a missing value"),
        (DEEP_TOP, f"Codes: {inputs.shown('dcn_codes')} features",
         f"an embedding of {inputs.shown('dcn_code_width')} numbers each"),
    )  # fmt: skip
    for top, name, what in kinds:
        _box(canvas, left, top, width, DEEP_HEIGHT)
        page.text(left + PADDING, top + 0.06, name, size=SMALL_SIZE, bold=True)
        lines = "\n".join(page.wrapped(what, TINY, width - 2 * PADDING))
        page.text(left + PADDING, top + 0.06 + LINE, lines, size=TINY)
    _parameters(page, inputs, left, BOTTOM + 0.05, "dcn_code_parameters")


def _input(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The one input, its two parts as high as their share, and the bracket around all of it."""
    left, width = INPUT
    page.text(left + width / 2, 0.02, "Input", size=TEXT_SIZE, bold=True, align="center")
    page.text(left + width / 2, 0.02 + LINE, f"{inputs.shown('dcn_input_width')} numbers",
              size=TINY, align="center")  # fmt: skip
    top, height = INPUT_TOP, BOTTOM - INPUT_TOP
    first = height * inputs.value("dcn_value_inputs") / inputs.value("dcn_input_width")
    _box(canvas, left, top, width, height, SYSTEM_COLOURS["dcnv2"])
    canvas.hlines(top + first, left, left + width, color=SURFACE, linewidth=2.0)
    for middle, key in ((top + first / 2, "dcn_value_inputs"),
                        (top + (height + first) / 2, "dcn_code_inputs")):  # fmt: skip
        page.text(left + width / 2, middle - 0.06, inputs.shown(key), size=SMALL_SIZE, bold=True,
                  align="center")  # fmt: skip
    features_end = FEATURES[0] + FEATURES[1]
    for row in (CROSS_TOP, DEEP_TOP + 0.16):
        middle = row + DEEP_HEIGHT / 2
        _arrow(canvas, (features_end + 0.04, middle), (left - 0.04, middle))
    canvas.vlines(BRACKET, top, BOTTOM, color=SECONDARY, linewidth=1.0)
    canvas.hlines((top, BOTTOM), BRACKET - 0.04, BRACKET, color=SECONDARY, linewidth=1.0)


def _cross(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The cross layers one after another, with the input going into each of them."""
    left, width = BRANCH
    page.text(left, 0.02, "Cross layers", size=TEXT_SIZE, bold=True)
    layers = int(inputs.value("dcn_cross_layers"))
    each = (width - (layers - 1) * CROSS_GAP) / layers
    middle = CROSS_TOP + CROSS_HEIGHT / 2
    last = left + (layers - 1) * (each + CROSS_GAP) + each / 2
    canvas.hlines(AGAIN, BRACKET, last, color=SECONDARY, linewidth=1.0)
    page.text(left, AGAIN - 0.16, "the input goes into each of them again", size=TINY,
              colour=SECONDARY)  # fmt: skip
    for place in range(layers):
        at = left + place * (each + CROSS_GAP)
        _box(canvas, at, CROSS_TOP, each, CROSS_HEIGHT)
        page.text(at + each / 2, CROSS_TOP + 0.09, "multiplied\nand added", size=TINY,
                  align="center")  # fmt: skip
        _arrow(canvas, (at + each / 2, AGAIN), (at + each / 2, CROSS_TOP))
        _arrow(canvas, (BRACKET if place == 0 else at - CROSS_GAP + 0.03, middle),
               (at - 0.02, middle))  # fmt: skip
    _parameters(page, inputs, left, CROSS_TOP + CROSS_HEIGHT + 0.05, "dcn_cross_parameters")


def _deep(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The deep branch: two blocks that read the same input."""
    left, width = BRANCH
    page.text(left, DEEP_TOP - 0.2, "Deep branch", size=TEXT_SIZE, bold=True)
    each = (width - DEEP_GAP) / 2
    middle = DEEP_TOP + DEEP_HEIGHT / 2
    what = f"linear, normalised, SiLU, dropout {inputs.shown('dcn_dropout')}"
    for place, key in enumerate(("dcn_deep_first", "dcn_deep_second")):
        at = left + place * (each + DEEP_GAP)
        _box(canvas, at, DEEP_TOP, each, DEEP_HEIGHT)
        page.text(at + PADDING, DEEP_TOP + 0.06, f"{inputs.shown(key)} units", size=SMALL_SIZE,
                  bold=True)  # fmt: skip
        lines = "\n".join(page.wrapped(what, TINY, each - 2 * PADDING))
        page.text(at + PADDING, DEEP_TOP + 0.06 + LINE, lines, size=TINY)
        _arrow(canvas, (BRACKET if place == 0 else at - DEEP_GAP + 0.03, middle),
               (at - 0.02, middle))  # fmt: skip
    _parameters(page, inputs, left, BOTTOM + 0.05, "dcn_deep_parameters")


def _output(page: Page, canvas: Any, inputs: FigureInputs) -> None:
    """The last layer, which joins the two branches, and its score."""
    left, width = OUTPUT
    page.text(left, 0.02, "Output", size=TEXT_SIZE, bold=True)
    _box(canvas, left, CROSS_TOP, width, BOTTOM - CROSS_TOP)
    crossed, deep = inputs.shown("dcn_input_width"), inputs.shown("dcn_deep_second")
    text = (
        f"one linear layer over the {crossed} numbers of the last cross layer and the {deep} of the"
        " deep branch"
    )
    lines = page.wrapped(text, TINY, width - 2 * PADDING)
    page.text(left + PADDING, CROSS_TOP + 0.08, "\n".join(lines), size=TINY)
    page.text(left + PADDING, BOTTOM - 0.34, "one score for\none article", size=SMALL_SIZE,
              bold=True)  # fmt: skip
    canvas.hlines(BOTTOM - 0.42, left + PADDING, left + width - PADDING, color=BASELINE,
                  linewidth=0.6)  # fmt: skip
    end = BRANCH[0] + BRANCH[1]
    for middle in (CROSS_TOP + CROSS_HEIGHT / 2, DEEP_TOP + DEEP_HEIGHT / 2):
        _arrow(canvas, (end + 0.04, middle), (left - 0.03, middle))
    _parameters(page, inputs, left, BOTTOM + 0.05, "dcn_output_parameters")
