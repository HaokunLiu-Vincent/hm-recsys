"""The look that every figure of the report shares, and its drawing tools (v2-s7-m2).

Sizes are in inches and text sizes in points, as a printed page counts them: a figure is as wide as
the text of a page, so it is shown there at its own size. It is saved with enough pixels for a
screen.

THE COLOURS (validated with the palette checker of the chart guidelines; every pair is apart by a
CVD distance of 26 or more, where 8 is enough):
    - v1, the LightGBM ranker, DCNv2 and the blend keep theirs in every figure. Their lightness
      differs too (L* 72, 52, 63, 20), and in bars DCNv2 is hatched, so grey print tells them apart;
    - recall has a ramp of its own, one hue in three steps from light to dark, and the pre-ranker
      one colour. It is close to LightGBM's for a reader without green cones, so a figure that
      shows both names every mark;
    - text is ink or grey, never the colour of a mark.

matplotlib is loaded here and only while a figure is drawn: it lives in the dependency group
"figures", which only .venv-tools installs. A static import would fail the type check in .venv.
"""

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

WIDTH = 7.2
PIXELS_PER_INCH = 220
MARGIN = 0.12
# It comes with matplotlib, so every machine sets the same words in the same places. The pixels at the
# edges of letters and lines can still differ: a figure is the same file only on the machine that drew
# the committed one, and `make report-check` holds there.
FONT = "DejaVu Sans"
TITLE_SIZE = 11.5
TEXT_SIZE = 8.5
SMALL_SIZE = 7.5
LINE_HEIGHT = 1.32  # of the text size
ASCENT = 0.8  # from the top of a line to its baseline, of the text size
POINTS_PER_INCH = 72

SURFACE = "#ffffff"
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SYSTEM_COLOURS = {"v1": "#b0b0b0", "lightgbm": "#257de0", "dcnv2": "#f47230", "blend": "#0b2f63"}
SYSTEM_HATCHES = {"dcnv2": "////"}
RECALL_RAMP = ("#6fc4b3", "#2a9683", "#0a4a3f")
PRERANKER = "#8212b2"
OTHER = "#5c5c5c"  # what belongs to none of them
WASH = "#f5f5f5"
NOTE_GAP = 0.1  # inches between a figure's content and its note
SWATCH = 0.095  # inches: the side of a square that names a colour
MINUS = "\N{MINUS SIGN}"  # the sign that the report's changes have


def load_matplotlib() -> Any:
    """Load matplotlib with its drawing surface that needs no screen.

    Raises:
        RuntimeError: If it is not installed: the figures are drawn in .venv-tools.
    """
    try:
        matplotlib: Any = importlib.import_module("matplotlib")
    except ModuleNotFoundError as error:
        raise RuntimeError("matplotlib is only in .venv-tools: use `make report`") from error
    matplotlib.use("agg")
    matplotlib.rcParams.update({
        "font.family": FONT, "font.size": TEXT_SIZE, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": SECONDARY, "ytick.color": SECONDARY, "axes.edgecolor": BASELINE,
        "hatch.linewidth": 0.7, "svg.hashsalt": "hmrec", "text.parse_math": False,
    })  # fmt: skip
    return matplotlib


class Page:
    """One figure: a white page of the report's width, measured in inches from its top left."""

    def __init__(self, title: str, height: float, note: str) -> None:
        """Make the page and write its title and its note, both wrapped to the page's width.

        Args:
            title: The figure's finding.
            height: The height of the content between the title and the note, in inches.
            note: What a reader must know to read the figure.
        """
        load_matplotlib()
        self.plot: Any = importlib.import_module("matplotlib.pyplot")
        self._figure: Any = self.plot.figure(figsize=(WIDTH, 1.0), dpi=PIXELS_PER_INCH)
        lines = self.wrapped(title, TITLE_SIZE, WIDTH - 2 * MARGIN, bold=True)
        title_height = len(lines) * TITLE_SIZE * LINE_HEIGHT / POINTS_PER_INCH
        self.top = MARGIN + title_height + 0.1  # where the content begins
        self.content = height
        note_lines = self.wrapped(note, SMALL_SIZE, WIDTH - 2 * MARGIN)
        note_height = len(note_lines) * SMALL_SIZE * LINE_HEIGHT / POINTS_PER_INCH
        self.height = self.top + height + NOTE_GAP + note_height + MARGIN
        self._figure.set_size_inches(WIDTH, self.height)
        self._write(MARGIN, MARGIN, "\n".join(lines), TITLE_SIZE, INK, True, "left")
        self._write(MARGIN, self.top + height + NOTE_GAP, "\n".join(note_lines), SMALL_SIZE,
                    SECONDARY, False, "left")  # fmt: skip

    def axes(self, left: float, top: float, width: float, height: float) -> Any:
        """Axes at a place of the page, in inches; `top` counts from below the title."""
        below = self.height - self.top - top - height
        axes = self._figure.add_axes((left / WIDTH, below / self.height,
                                      width / WIDTH, height / self.height))  # fmt: skip
        axes.set_facecolor(SURFACE)
        for side in ("top", "right", "left", "bottom"):
            axes.spines[side].set_visible(False)
        axes.tick_params(length=0, labelsize=SMALL_SIZE)
        return axes

    def canvas(self) -> Any:
        """Axes over the whole content, with inches as its units and y downwards."""
        axes = self.axes(0.0, 0.0, WIDTH, self.content)
        axes.set_xlim(0, WIDTH)
        axes.set_ylim(self.content, 0)
        axes.set_xticks([])
        axes.set_yticks([])
        axes.patch.set_visible(False)
        return axes

    def text(self, left: float, top: float, text: str, size: float = TEXT_SIZE,
             colour: str = INK, bold: bool = False, align: str = "left") -> None:  # fmt: skip
        """Text at a place of the page, in inches, hanging from the top of its first line.

        Each line is set on its own baseline, so two texts with the same `top` stand on one line,
        whatever letters they hold.

        Args:
            left: From the left edge; with `align` "right" or "center" the text's end or middle.
            top: From below the title.
            text: The text; a line break is a new line.
            size: In points.
            colour: INK or SECONDARY.
            bold: True for bold.
            align: "left", "right" or "center".
        """
        self._write(left, self.top + top, text, size, colour, bold, align)

    def _write(self, left: float, top: float, text: str, size: float, colour: str, bold: bool,
               align: str) -> None:  # fmt: skip
        """The same, with `top` from the page's upper edge."""
        first = top + ASCENT * size / POINTS_PER_INCH
        for position, line in enumerate(text.split("\n")):
            baseline = first + position * LINE_HEIGHT * size / POINTS_PER_INCH
            self._figure.text(left / WIDTH, 1 - baseline / self.height, line, fontsize=size,
                              color=colour, fontweight="bold" if bold else "normal", ha=align,
                              va="baseline")  # fmt: skip

    def width_of(self, text: str, size: float, bold: bool = False) -> float:
        """The width of one line of text, in inches."""
        probe = self._figure.text(0, 0, text, fontsize=size,
                                  fontweight="bold" if bold else "normal")  # fmt: skip
        extent = probe.get_window_extent(self._figure.canvas.get_renderer())
        probe.remove()
        return extent.width / PIXELS_PER_INCH

    def wrapped(self, text: str, size: float, width: float, bold: bool = False) -> list[str]:
        """A text broken into lines that fit a width, in inches."""
        lines: list[str] = []
        for word in text.split():
            longer = f"{lines[-1]} {word}" if lines else word
            if lines and self.width_of(longer, size, bold) <= width:
                lines[-1] = longer
            else:
                lines.append(word)
        return lines

    def save(self, path: Path) -> None:
        """Write the page as a .png file that holds no date and no program's name."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._figure.savefig(path, dpi=PIXELS_PER_INCH, facecolor=SURFACE,
                             metadata={"Software": None})  # fmt: skip
        self.plot.close(self._figure)


def swatch(canvas: Any, left: float, top: float, system: str) -> None:
    """A square in the colour of a system, beside its name.

    Args:
        canvas: The page's canvas (Page.canvas), in inches.
        left: Its left edge.
        top: Its upper edge.
        system: A key of SYSTEM_COLOURS.
    """
    square(canvas, left, top, SYSTEM_COLOURS[system], SYSTEM_HATCHES.get(system))


def square(canvas: Any, left: float, top: float, colour: str, hatch: str | None = None) -> None:
    """A square in any colour, beside the name of what it stands for; see `swatch`."""
    canvas.bar(left, SWATCH, width=SWATCH, bottom=top, align="edge", color=colour,
               edgecolor=SURFACE, linewidth=0, hatch=hatch)  # fmt: skip


def percents(ticks: Sequence[float], signed: bool = False) -> list[str]:
    """The names of an axis's ticks, in whole percent.

    Args:
        ticks: Shares, or relative changes.
        signed: True for changes: "+2%", "0", with the minus sign of the report's numbers.
    """
    if not signed:
        return [f"{tick * 100:.0f}%" for tick in ticks]
    return [f"{tick * 100:+.0f}%".replace("-", MINUS) if tick else "0" for tick in ticks]
