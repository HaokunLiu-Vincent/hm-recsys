"""The limits of the score sources' signals: formula, file and judging (v2-s6-m3, part D).

The formula is the user's decision 5 of 2026-12-22, fixed before any history was read
(configs/v2/score_sources.yaml, limits): over the history of a signal, one value a week,

    m = the mean, s = the sample standard deviation (n - 1)
    the limit = m + 4 s, or m - 4 s, on the side that means worse; both, where both do
    a PSI's limit is at least 0.1; fewer than 8 weeks: no limit (recorded, nothing raised)

The limits are computed once, on the laptop, from the committed history tables
(scripts/v2_score_limits.py write) into configs/v2/score_source_limits.yaml, committed before the
first tick they judge and never changed after a result. The file also holds what a tick needs of the
history: the PSI's bin edges, the reference week's counts, and the strength of F1-V4. It names the
sha256 of the definitions it was computed under; a tick refuses limits of other definitions.

This module imports numpy and the tick's plain modules, neither torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hmrec.paths import ProjectPaths
from hmrec.tick_v2.monitoring import NOTHING, SAME_WEEK, Signal
from hmrec.tick_v2.score_sources import ABOVE, BELOW, BOTH, Definitions
from hmrec.tick_v2.settings import file_sha256

FLAG = "flag"
PSI = "psi"
DEFINITIONS_FILE = "configs/v2/score_sources.yaml"


@dataclass(frozen=True)
class Limit:
    """One signal's limits and the history behind them.

    Attributes:
        weeks: The history's weeks, oldest first.
        values: The signal's value in each.
        mean: Their mean.
        deviation: Their sample standard deviation (n - 1).
        lower: A value below it raises a flag (None: no lower limit).
        upper: A value above it raises a flag (None: no upper limit).
    """

    weeks: tuple[str, ...]
    values: tuple[float, ...]
    mean: float
    deviation: float
    lower: float | None
    upper: float | None

    def plain(self) -> dict[str, Any]:
        """As plain values for the limits file."""
        return {
            "weeks": list(self.weeks), "values": list(self.values), "mean": self.mean,
            "deviation": self.deviation, "lower": self.lower, "upper": self.upper,
        }  # fmt: skip


def signal_kind(name: str) -> str:
    """The kind of a signal's name ("item_cosine:r12" -> "item_cosine")."""
    return name.split(":", 1)[0]


def limit_of(
    name: str, history: Sequence[tuple[str, float]], definitions: Definitions
) -> Limit:  # fmt: skip
    """The limits of one signal by the formula (see the module docstring).

    Args:
        name: The signal ("item_cosine:r12", "psi:seq_dot").
        history: (week, value), oldest first; every value finite.
        definitions: configs/v2/score_sources.yaml.

    Raises:
        ValueError: If the history is empty or a value is not a number.
    """
    values = np.asarray([value for _, value in history], dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(
            f"{name}: the history {list(history)} has no value or one that is not finite"
        )
    mean = float(values.mean())
    deviation = float(values.std(ddof=1)) if values.size > 1 else float("nan")
    worse = definitions.worse[signal_kind(name)]
    lower = upper = None
    if values.size >= definitions.minimum_weeks:
        reach = definitions.deviations * deviation
        lower = mean - reach if worse in (BELOW, BOTH) else None
        upper = mean + reach if worse in (ABOVE, BOTH) else None
        if signal_kind(name) == PSI and upper is not None:
            upper = max(upper, definitions.psi_at_least)
    weeks = tuple(week for week, _ in history)
    return Limit(weeks, tuple(float(value) for value in values), mean, deviation, lower, upper)


@dataclass(frozen=True)
class Limits:
    """configs/v2/score_source_limits.yaml.

    Attributes:
        signals: Signal name -> its limits.
        edges: Column -> the PSI's inner bin edges.
        reference: Column -> the reference week's counts (the bins, then the missing values).
        reference_week: "T3".
        strength: Column -> (week, Recall@300) of the kept weeks, oldest first.
    """

    signals: Mapping[str, Limit]
    edges: Mapping[str, tuple[float, ...]]
    reference: Mapping[str, np.ndarray]
    reference_week: str
    strength: Mapping[str, tuple[tuple[str, float], ...]]


def document(limits: Limits, project_root: Path, tables: Sequence[Path]) -> dict[str, Any]:
    """The limits file's content; `tables` are the history tables it was computed from."""
    return {
        "milestone": "v2-s6-m3",
        "definitions": {"path": DEFINITIONS_FILE,
                        "sha256": file_sha256(project_root / DEFINITIONS_FILE)},
        "history_tables": [
            {"path": table.relative_to(project_root).as_posix(), "sha256": file_sha256(table)}
            for table in tables
        ],
        "signals": {name: limit.plain() for name, limit in sorted(limits.signals.items())},
        "psi": {
            "reference_week": limits.reference_week,
            "edges": {column: list(edges) for column, edges in sorted(limits.edges.items())},
            "counts": {column: [int(count) for count in counts]
                       for column, counts in sorted(limits.reference.items())},
        },
        "strength": {
            column: {"weeks": [week for week, _ in history],
                     "values": [value for _, value in history]}
            for column, history in sorted(limits.strength.items())
        },
    }  # fmt: skip


def parsed(raw: Mapping[str, Any]) -> Limits:
    """The limits of the file's parsed document."""

    def number(value: Any) -> float | None:
        return None if value is None else float(value)

    signals = {
        str(name): Limit(
            tuple(entry["weeks"]), tuple(float(value) for value in entry["values"]),
            float(entry["mean"]), float(entry["deviation"]), number(entry["lower"]),
            number(entry["upper"]),
        )
        for name, entry in raw["signals"].items()
    }  # fmt: skip
    return Limits(
        signals=signals,
        edges={column: tuple(float(edge) for edge in edges)
               for column, edges in raw["psi"]["edges"].items()},
        reference={column: np.asarray(counts, dtype=np.int64)
                   for column, counts in raw["psi"]["counts"].items()},
        reference_week=str(raw["psi"]["reference_week"]),
        strength={
            column: tuple(zip(entry["weeks"], (float(value) for value in entry["values"]),
                              strict=True))
            for column, entry in raw["strength"].items()
        },
    )  # fmt: skip


def limits_path(paths: ProjectPaths, definitions: Definitions) -> Path:
    """The limits file the definitions name."""
    return paths.project_root / definitions.limits_file


def read_limits(paths: ProjectPaths, definitions: Definitions) -> Limits:
    """The committed limits.

    Raises:
        FileNotFoundError: If they were not written yet (a tick is refused by its guard).
        ValueError: If they were computed under other definitions.
    """
    path = limits_path(paths, definitions)
    if not path.exists():
        raise FileNotFoundError(
            f"{definitions.limits_file} is not written: the score sources' limits are computed "
            "from the history and committed before a tick starts"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sha256 = file_sha256(paths.project_root / DEFINITIONS_FILE)
    if raw["definitions"]["sha256"] != sha256:
        raise ValueError(f"{definitions.limits_file} was computed under other definitions")
    return parsed(raw)


def write_limits(path: Path, content: Mapping[str, Any]) -> None:
    """Write the limits file once.

    Raises:
        FileExistsError: If it exists.
    """
    with path.open("x", encoding="utf-8") as handle:
        handle.write(
            "# The limits of the score sources' signals, written ONCE by\n"
            "# scripts/v2_score_limits.py from the history tables named below, by the formula of\n"
            "# configs/v2/score_sources.yaml. Never edited, never written again after a result.\n"
        )
        yaml.safe_dump(dict(content), handle, sort_keys=False, width=100)


# ---------------------------------------------------------------- the judging


def raised_by(value: float, limit: Limit) -> str:
    """What a value raises against its limits."""
    if math.isnan(value):
        return f"{FLAG}: not a number"
    if limit.lower is not None and value < limit.lower:
        return f"{FLAG}: below {limit.lower:.6g} (mean {limit.mean:.6g})"
    if limit.upper is not None and value > limit.upper:
        return f"{FLAG}: above {limit.upper:.6g} (mean {limit.mean:.6g})"
    return NOTHING


def judged_values(
    values: Mapping[str, float], limits: Limits, recorded_only: Sequence[str] = ()
) -> list[Signal]:
    """A tick's update and distribution signals, judged by the fixed limits.

    Args:
        values: "<signal>:<source or column>" -> value.
        limits: The committed limits.
        recorded_only: Names whose value is recorded and not judged (another population).
    """
    signals = []
    for name, value in values.items():
        limit = limits.signals.get(name)
        if limit is None:
            signals.append(Signal(SAME_WEEK, name, value, (), NOTHING, DEFINITIONS_FILE))
            continue
        raised = NOTHING if name in recorded_only else raised_by(value, limit)
        signals.append(
            Signal(SAME_WEEK, name, value, limit.values, raised, DEFINITIONS_FILE, limit.mean)
        )
    return signals
