"""The walk of v2-s5-m0: which parts have finished and which may run now (§5.14).

A part may run when every part it waits for (`after`) has finished and it has not. A part of a
T week may run only once the rehearsal of the evaluation has passed: configs/v2/final_test.yaml
makes every such part wait for r-eval (checked when the settings load), and r-eval writes its
parts row only after its rehearsal row says "passed"; resolve checks the row too.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.final_test.records import finished_parts
from hmrec.final_test.settings import FinalTestSettings

PASSED = "passed"
REHEARSAL_COLUMNS = (
    "status", "week", "n_checks", "failed_checks", "fingerprint", "image_commit",
    "image_digest", "git_commit", "run_id", "checked_at",
)  # fmt: skip


@dataclass(frozen=True)
class FinalTestStatus:
    """Where m0 stands.

    Attributes:
        finished: The finished parts, in the config's order.
        runnable: The parts that may run now, in the config's order.
        rehearsal_passed: Whether the latest rehearsal row says passed.
    """

    finished: tuple[str, ...]
    runnable: tuple[str, ...]
    rehearsal_passed: bool


def rehearsal_passed(table: Path) -> bool:
    """Whether the latest row of the rehearsal table says passed (False without a table)."""
    if not table.exists():
        return False
    rows = read_rows(table, REHEARSAL_COLUMNS)
    return bool(rows) and rows[-1]["status"] == PASSED


def resolve(settings: FinalTestSettings, finished: set[str], passed: bool) -> FinalTestStatus:
    """The walk (see the module docstring)."""
    order = list(settings.parts)
    runnable = []
    for name in order:
        part = settings.parts[name]
        if name in finished or not set(part.after) <= finished:
            continue
        if not part.is_rehearsal and not passed:
            continue
        runnable.append(name)
    done = tuple(name for name in order if name in finished)
    return FinalTestStatus(done, tuple(runnable), passed)


def status_of(settings: FinalTestSettings, results: Path, rehearsal_table: Path) -> FinalTestStatus:
    """The walk from m0's state's tables."""
    return resolve(settings, finished_parts(results), rehearsal_passed(rehearsal_table))


def require_runnable(status: FinalTestStatus, part: str) -> None:
    """A job runs only a part the walk names as runnable.

    Raises:
        ValueError: Otherwise (finished, waiting, or a T part before the rehearsal passed).
    """
    if part not in status.runnable:
        raise ValueError(f"{part} is not runnable now; runnable: {list(status.runnable)}, "
                         f"finished: {list(status.finished)}, rehearsal passed: "
                         f"{status.rehearsal_passed}")  # fmt: skip
