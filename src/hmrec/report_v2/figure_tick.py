"""The figure `tick`: one weekly run for every customer, task by task (v2-s7-m2).

One row per task, from its creation to its end in minutes after the run's start: a pale part while
it waits for a machine, then a bar while it computes. The colour says which model it works on. What
the tasks are called in the records, and what they do, is a list of the config.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from hmrec.report_v2.drawing import (
    BASELINE,
    GRID,
    MARGIN,
    OTHER,
    PRERANKER,
    RECALL_RAMP,
    SMALL_SIZE,
    SURFACE,
    SYSTEM_COLOURS,
    SYSTEM_HATCHES,
    WIDTH,
    Page,
)
from hmrec.report_v2.figure_record import FigureInputs
from hmrec.report_v2.tables import Row

# Inches.
LABELS = 2.5
PLOT = WIDTH - LABELS - MARGIN - 0.1
TOP = 0.02
ROW, THIN_ROW = 0.135, 0.062  # a task of its own; one of the tasks of a loop
SPACE = 0.07  # between two blocks
FOOT = 0.24

FARTHEST = 132  # minutes
TICKS = (0, 30, 60, 90, 120)
WAIT = "#dcdcdc"
COLOURS = {
    "plain": OTHER,
    "recall": RECALL_RAMP[1],
    "prerank": PRERANKER,
    "lightgbm": SYSTEM_COLOURS["lightgbm"],
    "dcnv2": SYSTEM_COLOURS["dcnv2"],
}
HEADINGS = {"close": "closes the past week", "open": "opens the next week"}

Job = tuple[float, float, float]  # created, started, finished, in minutes after the run's start


@dataclass(frozen=True)
class Task:
    """A task of the run, or the equal tasks of a loop.

    Attributes:
        block: The part of the run it stands in.
        words: What it does.
        model: The model it works on, a key of COLOURS.
        jobs: Its jobs, by their start.
    """

    block: str
    words: str
    model: str
    jobs: Sequence[Job]

    @property
    def row(self) -> float:
        """The height of one job's row, in inches: the jobs of a loop get thin ones."""
        return ROW if len(self.jobs) == 1 else THIN_ROW

    @property
    def height(self) -> float:
        """The height of all its rows, in inches."""
        return self.row * len(self.jobs)


def draw(inputs: FigureInputs) -> Page:
    """Draw the figure and return its page."""
    tasks = _tasks(inputs)
    blocks = tuple(dict.fromkeys(task.block for task in tasks))
    height = sum(task.height for task in tasks) + SPACE * (len(blocks) - 1)
    page = Page(inputs.title, TOP + height + FOOT, inputs.note)
    axes = _frame(page, height)
    top = 0.0
    for block in blocks:
        if block in HEADINGS:
            page.text(WIDTH - MARGIN, TOP + top + 0.02, HEADINGS[block], size=SMALL_SIZE,
                      bold=True, align="right")  # fmt: skip
        for task in (task for task in tasks if task.block == block):
            page.text(MARGIN, TOP + top + 0.018, task.words, size=SMALL_SIZE)
            _bars(axes, task, top)
            top += task.height
        top += SPACE
    return page


def _tasks(inputs: FigureInputs) -> list[Task]:
    """The tasks of the run, in the order of the config's list."""
    (run,) = inputs.series("tick_run")
    jobs = _jobs_by_name(inputs.series("tick_tasks"), run["created_at_utc"])
    tasks: list[Task] = []
    for item in inputs.items("weekly_tasks"):
        own = jobs[inputs.word("weekly_tasks", item, "row")]
        words = inputs.word("weekly_tasks", item, "words")
        if len(own) > 1:
            words = f"{inputs.shown('shards')} {words}"
        block = inputs.word("weekly_tasks", item, "block")
        tasks.append(Task(block, words, inputs.word("weekly_tasks", item, "model"), own))
    return tasks


def _jobs_by_name(rows: Sequence[Row], start: str) -> dict[str, list[Job]]:
    """The name of a task in the records -> its jobs, by their start."""
    first = datetime.fromisoformat(start)
    jobs: dict[str, list[Job]] = {}
    for row in rows:
        times = (row["created_at_utc"], row["started_at_utc"], row["finished_at_utc"])
        created, started, finished = (
            (datetime.fromisoformat(time) - first).total_seconds() / 60 for time in times
        )
        jobs.setdefault(row["display_name"], []).append((created, started, finished))
    return {name: sorted(own, key=lambda job: job[1]) for name, own in jobs.items()}


def _frame(page: Page, height: float) -> Any:
    """The axis of minutes, over rows in inches downwards."""
    axes = page.axes(LABELS, TOP, PLOT, height)
    axes.set_xlim(0, FARTHEST)
    axes.set_ylim(height, 0)
    axes.set_yticks([])
    axes.set_xticks(TICKS, [f"{tick} min" if tick else "start" for tick in TICKS])
    axes.vlines(TICKS, 0, height, color=GRID, linewidth=0.6, zorder=0)
    axes.vlines(0, 0, height, color=BASELINE, linewidth=1.0, zorder=0)
    return axes


def _bars(axes: Any, task: Task, top: float) -> None:
    """The bars of one task's jobs, downwards from `top`."""
    hatch = SYSTEM_HATCHES.get(task.model)
    for created, started, finished in task.jobs:
        middle = top + task.row / 2
        axes.barh(middle, started - created, height=task.row * 0.3, left=created, color=WAIT,
                  linewidth=0, zorder=1)  # fmt: skip
        axes.barh(middle, finished - started, height=task.row * 0.78, left=started,
                  color=COLOURS[task.model], edgecolor=SURFACE, linewidth=0, hatch=hatch,
                  zorder=2)  # fmt: skip
        top += task.row
