"""The look the figures share (hmrec.report_v2.drawing; v2-s7-m2).

matplotlib is not installed where these tests run, so they check what needs no drawing: the colours
of the systems, the names of an axis's ticks, and the message where matplotlib is missing.
`make report-check` draws the figures again and compares the files.

THE COLOURS: each system keeps one in every figure, and a reader must tell them apart without
seeing red or green, and in grey print.
"""

import importlib
import itertools
from typing import Any

import pytest

from hmrec.report_v2.drawing import (
    MINUS,
    OTHER,
    PRERANKER,
    RECALL_RAMP,
    SYSTEM_COLOURS,
    SYSTEM_HATCHES,
    load_matplotlib,
    percents,
)

# How a reader without red (protanopia) or green (deuteranopia) cones sees linear red, green and
# blue (Machado, Oliveira and Fernandes 2009, severity 1.0).
SIGHT = {
    "full": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "no red": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "no green": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413),
                 (-0.011820, 0.042940, 0.968881)),
}  # fmt: skip
# Linear red, green and blue -> the cones of OKLab, and their cube roots -> OKLab.
TO_CONES = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
TO_OKLAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.4072417643, -0.4331457410),
)
APART_ENOUGH = 0.08  # the palette checker's limit for readers without red or green cones

Triple = tuple[float, float, float]


def _times(matrix: tuple[Triple, ...], vector: Triple) -> Triple:
    first, second, third = (sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix)
    return first, second, third


def _linear(colour: str) -> Triple:
    """The linear red, green and blue of a colour like "#257de0"."""
    parts = [int(colour[place : place + 2], 16) / 255 for place in (1, 3, 5)]
    first, second, third = (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4
                            for part in parts)  # fmt: skip
    return first, second, third


def _oklab(colour: str, sight: str) -> Triple:
    """A colour as one reader sees it, in a space where distances are differences seen."""
    red, green, blue = (min(1.0, max(0.0, part)) for part in _times(SIGHT[sight], _linear(colour)))
    first, second, third = (cone ** (1 / 3) for cone in _times(TO_CONES, (red, green, blue)))
    return _times(TO_OKLAB, (first, second, third))


def _lightness(colour: str) -> float:
    """The lightness L* of a colour from 0 to 100: what is left of it in grey print."""
    red, green, blue = _linear(colour)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return 116 * luminance ** (1 / 3) - 16


@pytest.mark.parametrize("sight", list(SIGHT))
def test_the_systems_are_told_apart_by_every_reader(sight: str) -> None:
    for first, second in itertools.combinations(SYSTEM_COLOURS, 2):
        seen = (_oklab(SYSTEM_COLOURS[name], sight) for name in (first, second))
        distance = sum((a - b) ** 2 for a, b in zip(*seen, strict=True)) ** 0.5
        assert distance >= APART_ENOUGH, (first, second, sight)


def test_the_systems_are_told_apart_in_grey_print() -> None:
    steps = {name: _lightness(colour) for name, colour in SYSTEM_COLOURS.items()}
    for first, second in itertools.combinations(steps, 2):
        assert abs(steps[first] - steps[second]) >= 8, (first, second)
    # DCNv2 lies between v1 and LightGBM, so its bars have a hatch as well.
    assert steps["v1"] > steps["dcnv2"] > steps["lightgbm"] > steps["blend"]
    assert list(SYSTEM_HATCHES) == ["dcnv2"]


def test_the_pre_ranker_is_told_apart_from_all_that_stands_beside_it() -> None:
    beside = (*SYSTEM_COLOURS.values(), *RECALL_RAMP, OTHER)
    for sight, other in itertools.product(SIGHT, beside):
        seen = (_oklab(colour, sight) for colour in (PRERANKER, other))
        distance = sum((a - b) ** 2 for a, b in zip(*seen, strict=True)) ** 0.5
        assert distance >= APART_ENOUGH, (other, sight)


def test_the_ticks_of_an_axis_are_written_like_the_numbers() -> None:
    assert percents([0.0, 0.25, 0.5]) == ["0%", "25%", "50%"]
    # A change has a sign, but none stands at nothing; the minus sign is the report's.
    assert percents([-0.02, 0.0, 0.04], signed=True) == [f"{MINUS}2%", "0", "+4%"]


def test_a_missing_matplotlib_is_said_in_words(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_installed(name: str) -> Any:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", not_installed)
    with pytest.raises(RuntimeError, match="make report"):
        load_matplotlib()
