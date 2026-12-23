"""The scan of the kept R12 checkpoints (drill 9b; docs/mlops_v2.md §15; configs/v2/drills.yaml).

Drill 9b serves the K week from an R12 checkpoint that is not the update of T4, while every record
names it as that update. Which checkpoint is decided by a rule that was recorded before this scan
ran (scan.rule):

    the least stale checkpoint with at least one of R12's two update signals outside its limit by
    one standard deviation of the history or more; if there is none, the oldest

For every kept checkpoint the scan computes what the K tick would record if that checkpoint stood
in the update's place: item_cosine:r12 and neighbour_overlap:r12, by the tick's own functions
(hmrec.tick_v2.score_sources), of the vectors the checkpoint made in its own week against the T4
release's, over the probe articles of K's anchor. The article side of the vectors depends on the
checkpoint alone, so the week they were made in does not matter. R6's two signals are computed
beside them, from the same weeks. The first row is a control: the smoke's own update of T4, whose
values the smoke's K tick recorded.

Nothing of the system is selected with the scan, and it reads no label. The cloud part that fills
the table is hmrec.drills.cloud. This module loads neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from hmrec.drills.settings import ScanCheckpoint, ScanSettings
from hmrec.tick_v2.score_limits import Limit, Limits
from hmrec.tick_v2.score_sources import (
    Definitions,
    mean_cosine,
    read_items,
    vector_overlap,
)

SCAN_TABLE = "stale_scan.csv"
CONTROL = "K"  # the `predicts` of the control's row
ITEM_COSINE, NEIGHBOUR_OVERLAP = "item_cosine", "neighbour_overlap"
SIGNALS = ("item_cosine:r12", "neighbour_overlap:r12", "item_cosine:r6", "neighbour_overlap:r6")
CHOSEN = "yes"
TOLERANCE = 1.0e-6  # docs/mlops_v2.md §2, rule 9: x max(1, |the value|)
SCAN_COLUMNS = (
    "position", "predicts", "after", "file", "sha256", "size_bytes", "probe_articles",
    *(column for name in SIGNALS for column in (name, f"limit of {name}",
                                                f"deviations beyond the limit of {name}")),
    "chosen", "reason",
)  # fmt: skip


def beyond(value: float, limit: Limit) -> float:
    """How many standard deviations of the history a value lies beyond its limit.

    Negative: the value is inside. For two limits, the side it is nearer to breaking.

    Raises:
        ValueError: If the signal has no limit.
    """
    gaps = [limit.lower - value] if limit.lower is not None else []
    if limit.upper is not None:
        gaps.append(value - limit.upper)
    if not gaps:
        raise ValueError("a signal without a limit cannot choose a checkpoint")
    return max(gaps) / limit.deviation


def limit_text(limit: Limit) -> str:
    """The limit in words: below its lower side, above its upper side, or both."""
    sides = [("below", limit.lower), ("above", limit.upper)]
    return " or ".join(f"{word} {value!r}" for word, value in sides if value is not None)


def scan_values(
    before: Mapping[str, Path],
    after: Mapping[str, Path],
    probe: np.ndarray,
    definitions: Definitions,
) -> dict[str, float]:
    """The signals of SIGNALS for one checkpoint, as a tick computes them.

    Args:
        before: Source ("r12", "r6") -> the T4 release's committed vectors folder.
        after: Source -> the vectors folder the checkpoint made.
        probe: int32 [n], sorted: the probe articles of K's anchor.
        definitions: configs/v2/score_sources.yaml.
    """
    values: dict[str, float] = {}
    for source, folder in after.items():
        old, new = read_items(before[source], definitions), read_items(folder, definitions)
        overlap = vector_overlap(old, new, probe, definitions.probe.neighbours)
        values[f"{ITEM_COSINE}:{source}"] = mean_cosine(old, new, probe)
        values[f"{NEIGHBOUR_OVERLAP}:{source}"] = overlap
    return values


def scan_row(
    position: int, checkpoint: ScanCheckpoint, size: str, probe: int,
    values: Mapping[str, float], limits: Limits,
) -> dict[str, str]:  # fmt: skip
    """One checkpoint's row of SCAN_COLUMNS, not chosen yet; `size` is its file's, in bytes."""
    row = {"position": str(position), "predicts": checkpoint.predicts, "after": checkpoint.after,
           "file": checkpoint.file, "sha256": checkpoint.sha256, "size_bytes": size,
           "probe_articles": str(probe), "chosen": "", "reason": ""}  # fmt: skip
    for name in SIGNALS:
        limit = limits.signals[name]
        row[name] = repr(values[name])
        row[f"limit of {name}"] = limit_text(limit)
        row[f"deviations beyond the limit of {name}"] = repr(beyond(values[name], limit))
    return {column: row[column] for column in SCAN_COLUMNS}


def far_out(row: Mapping[str, str], settings: ScanSettings) -> list[str]:
    """The rule source's signals that lie far enough beyond their limits in one row of the scan.

    Far enough is rule.beyond_limit_deviations standard deviations of the history or more. A tick
    that runs on this checkpoint must flag each of them (drill 9b's row scan_values): the deviation
    is far more than two encodings of one checkpoint can differ by.
    """
    mine = [name for name in SIGNALS if name.endswith(f":{settings.source}")]
    beyond_by = {name: float(row[f"deviations beyond the limit of {name}"]) for name in mine}
    return [name for name, gap in beyond_by.items() if gap >= settings.deviations]


def choose(rows: Sequence[Mapping[str, str]], settings: ScanSettings) -> list[dict[str, str]]:
    """The rows with the rule's choice marked in `chosen` and `reason` (see the module docstring).

    Args:
        rows: The rows of scan_row: the control first, then the least stale checkpoint first.
        settings: The scan's settings (rule.source, rule.beyond_limit_deviations).

    Raises:
        ValueError: If there is no checkpoint besides the control.
    """
    candidates = [row for row in rows if row["predicts"] != CONTROL]
    if not candidates:
        raise ValueError("the scan holds no checkpoint to choose from")
    position, reason = candidates[-1]["position"], "no checkpoint is far enough out: the oldest"
    for row in candidates:
        far = far_out(row, settings)
        if far:
            position = row["position"]
            reason = (f"the least stale one with a signal {settings.deviations:g} deviation(s) "
                      f"beyond its limit: {', '.join(far)}")  # fmt: skip
            break
    return [{**row, "chosen": CHOSEN if row["position"] == position else "",
             "reason": reason if row["position"] == position else ""} for row in rows]  # fmt: skip


def chosen_row(rows: Sequence[Mapping[str, str]]) -> Mapping[str, str]:
    """The row the rule chose.

    Raises:
        ValueError: If not exactly one row is marked.
    """
    marked = [row for row in rows if row["chosen"] == CHOSEN]
    if len(marked) != 1:
        raise ValueError(f"the scan marks {len(marked)} checkpoints as chosen, expected one")
    return marked[0]


def recorded_values(monitoring: Sequence[Mapping[str, str]], anchor: str) -> dict[str, float]:
    """The signals of SIGNALS that a K tick recorded.

    Args:
        monitoring: The rows of its state's monitoring.csv.
        anchor: The tick's anchor, "2020-09-23".
    """
    return {row["signal"]: float(row["value"]) for row in monitoring
            if row["anchor"] == anchor and row["signal"] in SIGNALS}  # fmt: skip


def chosen_checkpoint(
    rows: Sequence[Mapping[str, str]], recorded: Mapping[str, float], settings: ScanSettings
) -> tuple[ScanCheckpoint, int]:
    """The checkpoint drill 9b serves and its file's size, from the scan's table.

    Args:
        rows: The scan's table.
        recorded: What the smoke's K tick recorded (recorded_values).
        settings: The scan's settings.

    Raises:
        ValueError: If the control is not what the tick recorded, or the chosen row is not the
            rule's own choice or not a checkpoint of the config.
    """
    problems = control_problems(rows, recorded)
    if problems:
        raise ValueError(f"the scan does not compute what a tick computes: {problems}")
    chosen = chosen_row(rows)
    if chosen_row(choose(rows, settings))["position"] != chosen["position"]:
        raise ValueError("the chosen row is not the rule's choice on these values")
    (checkpoint,) = [one for one in settings.checkpoints
                     if (one.file, one.sha256) == (chosen["file"], chosen["sha256"])]  # fmt: skip
    return checkpoint, int(chosen["size_bytes"])


def control_problems(
    rows: Sequence[Mapping[str, str]], recorded: Mapping[str, float]
) -> list[str]:  # fmt: skip
    """What differs between the control's row and what the smoke's K tick recorded.

    Args:
        rows: The scan's table.
        recorded: Signal -> the value of the smoke's K tick (its monitoring.csv, same week).

    Returns:
        [] if every signal is within TOLERANCE x max(1, |the value|): the scan computes what a
        tick computes, so its other rows may choose the drill's checkpoint.
    """
    (control,) = [row for row in rows if row["predicts"] == CONTROL]
    problems = []
    for name in SIGNALS:
        gap = abs(float(control[name]) - recorded[name])
        if not gap <= TOLERANCE * max(1.0, abs(recorded[name])):
            problems.append(
                f"{name}: the scan {control[name]}, the smoke's tick {recorded[name]!r}"
            )
    return problems
