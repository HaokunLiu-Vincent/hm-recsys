"""The walk of v2-s5-m3: which parts have finished and which may run now (§5.16).

A part may run when every part it waits for (`after`) has finished and it has not. Every part
at depth 1,500 waits, through its `after` chain, for the control check (c-compare, checked when
the settings load), and c-compare writes its parts row only after every check of the control
passed. The T evaluation waits for the V evaluation.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass
from pathlib import Path

from hmrec.depth_followup.records import finished_parts
from hmrec.depth_followup.settings import DepthSettings


@dataclass(frozen=True)
class DepthStatus:
    """Where m3 stands.

    Attributes:
        finished: The finished parts, in the config's order.
        runnable: The parts that may run now, in the config's order.
    """

    finished: tuple[str, ...]
    runnable: tuple[str, ...]


def resolve(settings: DepthSettings, finished: set[str]) -> DepthStatus:
    """The walk (see the module docstring)."""
    order = list(settings.parts)
    runnable = tuple(
        name for name in order
        if name not in finished and set(settings.parts[name].after) <= finished
    )  # fmt: skip
    return DepthStatus(tuple(name for name in order if name in finished), runnable)


def status_of(settings: DepthSettings, results: Path) -> DepthStatus:
    """The walk from m3's state's parts rows."""
    return resolve(settings, finished_parts(results))


def require_runnable(status: DepthStatus, part: str) -> None:
    """A job runs only a part the walk names as runnable.

    Raises:
        ValueError: Otherwise (finished, or waiting for another part).
    """
    if part not in status.runnable:
        raise ValueError(f"{part} is not runnable now; runnable: {list(status.runnable)}, "
                         f"finished: {list(status.finished)}")  # fmt: skip
